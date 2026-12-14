"""Batch V2.2 snapshots by prefix length and restore the exact original order."""
import numpy as np
import torch

from run_predictions import api, digest, WEIGHT_SHA, PROBS
from src import encoding as enc
from yaku_fast_model import make_model


BASE = api.EVENT_TOKEN_OFFSET


class Engine:
    def __init__(self, precision="fp32", batch_size=256, graphs=True):
        if precision not in ("fp32", "fp16") or batch_size < 1:
            raise ValueError("Invalid precision or batch size")
        if digest(api.DEFAULT_WEIGHTS) != WEIGHT_SHA or len(set(PROBS)) != 44:
            raise ValueError("Unexpected weights or labels")
        if not torch.cuda.is_available():
            raise RuntimeError("Enable a CUDA GPU runtime for the fast predictor")
        torch.set_float32_matmul_precision("highest")
        self.precision, self.batch_size, self.graphs = precision, batch_size, graphs
        self.reference = api.YakuPredictor(use_bf16=False)
        self.device = self.reference.device
        self.model = make_model(self.reference, precision)
        self._graphs = {}
        self._pool = None
        self._stream = torch.cuda.Stream()
        self._stream.wait_stream(torch.cuda.current_stream())
        self._tiles = torch.tensor(np.stack((enc.STATIC_TILE_IDS, enc.STATIC_TILE_SUITS,
                                             enc.STATIC_TILE_NUMBERS), axis=1), device=self.device)
        self._han = torch.tensor(enc.YAKUHAI_HAN_TABLE, device=self.device)
        self._padding = torch.tensor([0, api.SEAT_NA, api.SEAT_NA, api.TILE_NA, api.TILE_NA,
                                      api.TILE_NA, 0, 0, 0, 0, 0], dtype=torch.uint8, device=self.device)

    def decode(self, rnd, seats, scores, tiles, lengths, events):
        """Expand the compact release features on the GPU. Events are seat-relative."""
        n = len(rnd)
        scores = scores.float()
        numbers = torch.stack((scores / 100000, (scores - scores[:, :1]) / 10000), dim=-1)
        unseen = 4 - tiles[:, :, 0:1] - tiles[:, :, 2:3]
        han = self._han[rnd[:, 0].long(), seats[:, 0, 1].long()]
        tc = torch.cat((self._tiles.expand(n, -1, -1), tiles[:, :, :3], unseen,
                        tiles[:, :, 3:4], han), dim=-1)
        age = lengths[:, None] - 1 - torch.arange(events.shape[1], device=self.device)
        valid = torch.cat((torch.ones((n, BASE), dtype=torch.bool, device=self.device), age >= 0), 1)
        return dict(round_cat=rnd[:, :12].long(), round_flag=rnd[:, 12:14].float(),
                    round_num=rnd[:, 14:15].float() / enc.LIVE_WALL_SIZE,
                    seat_cat=seats[:, :, :9].long(), seat_flag=seats[:, :, 9:14].float(),
                    seat_num=numbers, tile_cat=tc.long(), tile_flag=tiles[:, :, 4:9].float(),
                    event_cat=events[:, :, :7].long(), event_flag=events[:, :, 7:11].float(),
                    event_num=age.clamp_min(0).float().unsqueeze(2) / 128,
                    event_len=lengths, valid_mask=valid)

    def _score(self, *inputs):
        return self.model(**self.decode(*inputs)).float().sigmoid()

    def _replay(self, inputs, width):
        # All graphs run serially on one stream. Copy each result before reusing the pool.
        if not self.graphs or width > 160:
            return self._score(*inputs)
        if width not in self._graphs:
            static = [x.contiguous().clone() for x in inputs]
            for _ in range(2):
                self._score(*static)
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=self._pool, capture_error_mode="thread_local")
            try:
                output = self._score(*static)
            finally:
                graph.capture_end()
            self._pool = graph.pool()
            self._graphs[width] = graph, static, output
        graph, static, output = self._graphs[width]
        for dst, src in zip(static, inputs):
            dst.copy_(src)
        graph.replay()
        return output

    def _upload(self, x):
        return torch.as_tensor(np.ascontiguousarray(x)).to(self.device, non_blocking=True)

    @torch.inference_mode()
    def predict(self, encoded):
        lengths = np.asarray(encoded["lengths"], dtype=np.int64)
        offsets = np.asarray(encoded["offsets"], dtype=np.int64)
        n = len(lengths)
        if not n:
            return np.empty((0, len(PROBS)), dtype=np.float32)
        if ((lengths < 0) | (offsets < 0) | (offsets + lengths > len(encoded["events"]))).any():
            raise ValueError("Bad event prefix")
        b = self.batch_size
        order = np.argsort(lengths, kind="stable")
        # Only the very last batch may need repeated states, discarded before export.
        order = np.pad(order, (0, (-n) % b), mode="edge")
        widths = ((lengths[order[b-1::b]] + BASE + 7) // 8) * 8
        self._stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._stream):
            permutation = self._upload(order)
            compact = [self._upload(encoded[key]).index_select(0, permutation) for key in
                       ("snap_round", "snap_seats_cat", "snap_scores", "snap_tiles")]
            lens = self._upload(lengths[order])
            # Use a reserved sentinel for padding. No future event enters any prefix.
            events = torch.cat((self._upload(encoded["events"]), self._padding[None]), 0)
            pos = torch.arange(int(widths[-1]) - BASE, device=self.device)[None, :]
            idx = torch.where(pos < lens[:, None], self._upload(offsets[order])[:, None] + pos,
                              len(events) - 1)
            prefixes = events.index_select(0, idx.flatten()).view(*idx.shape, 11)
            result = torch.empty((len(order), len(PROBS)), device=self.device, dtype=torch.float32)
            for j, width in enumerate(widths.tolist()):
                sl = slice(j*b, (j+1)*b)
                batch = [arr[sl] for arr in compact] + [lens[sl], prefixes[sl, :width-BASE]]
                result[sl].copy_(self._replay(batch, width))
            restored = torch.empty_like(result[:n])
            restored.index_copy_(0, permutation[:n], result[:n])
            probs = restored.cpu().numpy()
        if not np.isfinite(probs).all() or probs.min() < 0 or probs.max() > 1:
            raise ValueError("Invalid yaku probabilities")
        return probs
