"""Inference for the frozen v2.2 predictor on batches from predict._collate_decoded.

The original module and its FP32 parameters remain available for validation.
Keep FP32 matmul precision at 'highest' and run without autocast. Warm the
callable on each input shape before capturing a CUDA graph.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

if __package__:
    from .yaku_fast_norm import make_norm
else:
    from yaku_fast_norm import make_norm


_EVENT = 39
_TILES = 35
_SEATS = 5
_STAGES = 4
_TIMES = 14


def _pairs(net):
    """Map two token identities to a compact (type, tile, seat) relation ID."""
    # There are 39 fixed identities and 5 * 35 possible (actor, main tile) pairs.
    # The tile and seat tables already contain the NA rows used by the release.
    ident = torch.arange(_EVENT + _SEATS * _TILES)
    kind = (ident >= 1).long() + (ident >= 5).long() + (ident >= _EVENT).long()
    tile = torch.where(ident >= _EVENT, (ident - _EVENT) % _TILES,
                       torch.where(ident >= 5, ident - 5, 34))
    seat = torch.where(ident >= _EVENT, (ident - _EVENT) // _TILES,
                       torch.where(kind == 1, ident - 1, 4))
    types = kind[:, None] * 4 + kind[None, :]
    tiles = net.tile_rel_table.cpu()[tile[:, None], tile[None, :]]
    seats = net.seat_rel_table.cpu()[seat[:, None], seat[None, :]]
    packed = (types * 24 + tiles) * 13 + seats
    unique, inverse = torch.unique(packed, return_inverse=True)
    device = net.head.weight.device
    unique = unique.to(device)
    offsets = (inverse.int() * (_STAGES * _TIMES)).to(device)
    return offsets, (unique // (24 * 13), unique // 13 % 24, unique % 13)


def _bias_table(bias, relations, dtype):
    """Sum the five learned biases in release order, rounding only at the end."""
    def pad(weight):
        return F.pad(weight, (0, 0, 0, 1))

    types, tiles, seats = relations
    pairs = bias.type_pair[types] + pad(bias.tile_rel)[tiles] + pad(bias.seat_rel)[seats]
    with_stage = pairs[:, None, :] + pad(bias.riichi_stage)
    with_time = with_stage[:, :, None, :] + pad(bias.time_rel)
    flat = with_time.flatten(0, 2).to(dtype)
    # Index zero masks a padded key for every head.
    return F.pad(flat, (0, 0, 1, 0), value=-torch.inf).T.contiguous()


def _time_classes(length, device):
    """Time lag for event pairs. Non-event keys receive the NA class."""
    pos = torch.arange(length, device=device, dtype=torch.int32)
    delta = pos[None, :] - pos[:, None]
    dist = delta.abs()
    mag = (dist >= 2).int() + (dist >= 4) + (dist >= 8)
    lag = torch.where(delta == 0, 0, mag + torch.where(delta < 0, 1, 5))
    return torch.where(pos[None, :] < _EVENT, 13, lag).int()


def _group(embeddings):
    """Concatenate equal-width vocabularies to gather their features together."""
    weight = torch.cat([emb.weight for emb in embeddings])
    sizes = [emb.num_embeddings for emb in embeddings]
    offsets = torch.tensor(sizes, device=weight.device)
    offsets = offsets.cumsum(0) - offsets

    def lookup(ids):
        return F.embedding(ids + offsets, weight).flatten(-2)

    return lookup


class _YakuRunner:
    def __init__(self, net, dtype):
        self.net = net
        self.norm = make_norm(net.head.weight.device, dtype)
        self.pair_offsets, relations = _pairs(net)
        self.prefix = torch.arange(_EVENT, device=net.head.weight.device, dtype=torch.int32)
        self.times = {}
        emb = net.embedder
        self.round_features = _group(emb.round_embs)
        self.seat_features = _group(emb.seat_embs)
        self.tile_features = _group(emb.tile_other_embs)
        self.event_features = _group(emb.event_other_embs[:3])
        self.layers = []
        for i, block in enumerate(net.layers):
            attn = block.attn
            last = i == len(net.layers) - 1
            kv = [attn.k_proj.weight, attn.v_proj.weight]
            proj = torch.cat(kv if last else [attn.q_proj.weight, *kv])
            self.layers.append((
                block, _bias_table(attn.rel_bias, relations, dtype),
                proj.to(dtype), attn.q_proj.weight.to(dtype) if last else None,
                attn.o_proj.weight.to(dtype), block.ffn_w1.weight.to(dtype),
                block.ffn_w2.weight.to(dtype),
            ))

    def _embed(self, valid_mask, round_cat, round_flag, round_num,
               seat_cat, seat_flag, seat_num, tile_cat, tile_flag,
               event_cat, event_flag, event_num):
        emb = self.net.embedder
        rnd = emb.round_proj(torch.cat((self.round_features(round_cat), round_flag, round_num), -1))
        seat = emb.seat_proj(torch.cat((self.seat_features(seat_cat), seat_flag, seat_num), -1))
        tile = emb.tile_proj(torch.cat((
            emb.tile_id_emb(tile_cat[..., 0]), self.tile_features(tile_cat[..., 1:]), tile_flag,
        ), -1))
        event = emb.event_proj(torch.cat((
            self.event_features(event_cat[..., :3]),
            emb.tile_id_emb(event_cat[..., 3:6]).flatten(-2),
            emb.event_other_embs[3](event_cat[..., 6]), event_flag, event_num,
        ), -1))
        event.mul_(valid_mask[:, _EVENT:, None])
        return torch.cat((rnd[:, None], seat, tile, event), dim=1)

    def _indices(self, cat, flags, lengths, mask):
        batch, length = mask.shape
        if length not in self.times:
            self.times[length] = _time_classes(length, mask.device)
        actor = cat[..., 1].int()
        identity = _EVENT + actor * _TILES + cat[..., 3].int()
        token = torch.cat((self.prefix.expand(batch, -1), identity), dim=1)
        index = self.pair_offsets[token[:, :, None], token[:, None, :]]
        stage = torch.where(flags[..., 2] > 0.5, 1, (flags[..., 3] > 0.5).int() * 2)
        stage = F.pad(torch.where(actor < 4, stage, 3), (_EVENT, 0), value=3)
        index.add_(stage[:, None, :] * _TIMES + 1)
        # Non-event queries use the age of an event key relative to this
        # snapshot. Event queries use a signed lag independent of the batch.
        pos = torch.arange(length - _EVENT, device=mask.device, dtype=torch.int32)
        age = lengths[:, None].int() - 1 - pos
        age_class = 9 + (age >= 4).int() + (age >= 8) + (age >= 16)
        index[:, :_EVENT, :_EVENT].add_(13)
        index[:, :_EVENT, _EVENT:].add_(age_class[:, None, :])
        index[:, _EVENT:, :].add_(self.times[length][_EVENT:])
        # Padded queries can never influence the round token. Every layer
        # excludes padded keys, including the final round-only attention.
        return index.masked_fill_(~mask[:, None, :], 0).long()

    @torch.inference_mode()
    def __call__(self, *, event_len, valid_mask, **inputs):
        batch, length = valid_mask.shape
        x = self._embed(valid_mask=valid_mask, **inputs)
        indices = self._indices(inputs["event_cat"], inputs["event_flag"], event_len, valid_mask)
        heads = self.net.config.n_heads
        width = self.net.config.head_dim

        def split(t):
            return t.view(batch, -1, heads, width).transpose(1, 2)

        # Delay each FFN residual addition until the next block so that the
        # normalizer can perform both operations in one pass over the tensors.
        branch = None
        for block, table, proj, q_only, out, w1, w2 in self.layers:
            x, norm = self.norm(x, branch, block.norm1.weight, block.norm1.eps)
            if q_only is None:
                q, k, v = F.linear(norm, proj).chunk(3, dim=-1)
            else:
                x = x[:, :1].contiguous()
                indices = indices[:, :1]
                q = F.linear(norm[:, :1], q_only)
                k, v = F.linear(norm, proj).chunk(2, dim=-1)

            bias = table.gather(1, indices.reshape(-1).expand(heads, -1))
            bias = bias.view(heads, batch, -1, length).transpose(0, 1)
            ctx = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=bias)
            attn = F.linear(ctx.transpose(1, 2).reshape(batch, -1, heads * width), out)
            x, norm = self.norm(x, attn, block.norm2.weight, block.norm2.eps)
            branch = F.linear(F.silu(F.linear(norm, w1), inplace=True), w2)
        return self.net.head(self.net.final_norm((x + branch)[:, 0]))


@torch.inference_mode()
def make_model(model, precision="fp32"):
    """Build an inference callable from a loaded, unmodified YakuPredictor."""
    if precision not in ("fp32", "fp16"):
        raise ValueError(f"Unknown inference precision {precision!r}")
    net = model.model
    if net.training or net.head.weight.dtype != torch.float32:
        raise ValueError("Expected the frozen FP32 predictor in eval mode")
    if precision == "fp16" and net.head.weight.device.type != "cuda":
        raise ValueError("Mixed FP16 inference requires CUDA")
    return _YakuRunner(net, torch.float16 if precision == "fp16" else torch.float32)
