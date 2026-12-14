"""Fused residual and RMS normalization for the 256-wide V2.2 model.

NVRTC ships with CUDA PyTorch distributions. Fall back to the original tensor
operations when the compiler or an appropriate CUDA device is unavailable.
"""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import sys
import warnings

import torch

_KERNEL = r"""
__device__ __forceinline__ float unpack(unsigned short h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}
__device__ __forceinline__ unsigned short pack(float x) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

extern "C" __global__ void residual_norm(
    const float* __restrict__ x, const void* __restrict__ add,
    const float* __restrict__ weight, float* __restrict__ sum,
    void* __restrict__ y, const float eps, const int rows) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    int start = row * 256 + lane;
    float part = 0.0f;
    float v[8];
    float scale[8];
    #pragma unroll
    for (int j=0; j<8; ++j) {
        float a = x[start+32*j];
        if (add) {
#ifdef HALF
            a += unpack(((const unsigned short*)add)[start+32*j]);
#else
            a += ((const float*)add)[start+32*j];
#endif
        }
        v[j] = a;
        scale[j] = weight[lane+32*j];
        if (add) sum[start+32*j] = a;
        part += a*a;
    }
    #pragma unroll
    for (int i=16; i>0; i>>=1)
        part += __shfl_xor_sync(0xffffffff, part, i);
    float inv = rsqrtf(part * (1.0f/256) + eps);
    #pragma unroll
    for (int j=0; j<8; ++j) {
        float z = v[j] * inv * scale[j];
#ifdef HALF
        ((unsigned short*)y)[start+32*j] = pack(z);
#else
        ((float*)y)[start+32*j] = z;
#endif
    }
}
"""


def _nvrtc():
    lib = Path(torch.__file__).parent / "lib"
    if sys.platform == "win32":
        candidates = [*lib.glob("nvrtc64*.dll"), *(Path(sys.prefix) / "bin").glob("nvrtc64*.dll"),
                      *(Path(sys.prefix) / "Library/bin").glob("nvrtc64*.dll")]
    else:
        roots = [lib, lib.parent.parent / "nvidia/cuda_nvrtc/lib", Path("/usr/local/cuda/lib64")]
        candidates = [p for root in roots for p in root.glob("libnvrtc.so*")]
        candidates += ["libnvrtc.so", "libnvrtc.so." + torch.version.cuda.split(".")[0]]
    for path in candidates:
        try:
            nv = ct.CDLL(str(path))
            if sys.platform == "win32":
                for builtin in path.parent.glob("nvrtc-builtins64*.dll"):
                    nv._builtins = ct.CDLL(str(builtin))
            return nv
        except OSError:
            continue
    raise OSError("NVRTC not found")


def _ok(code):
    if code:
        raise RuntimeError(f"CUDA compiler or driver returned {code}")


@lru_cache(maxsize=4)
def _load(index, half):
    nv = _nvrtc()
    driver = ct.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    device = torch.device("cuda", index)
    major, minor = torch.cuda.get_device_capability(device)
    program = ct.c_void_p()
    _ok(nv.nvrtcCreateProgram(ct.byref(program), _KERNEL.encode(), b"norm.cu", 0, None, None))
    options = [f"--gpu-architecture=compute_{major}{minor}".encode()]
    if half:
        options.append(b"-DHALF")
    try:
        n = ct.c_size_t()
        rc = nv.nvrtcCompileProgram(program, len(options), (ct.c_char_p * len(options))(*options))
        if rc:
            nv.nvrtcGetProgramLogSize(program, ct.byref(n))
            log = ct.create_string_buffer(n.value)
            nv.nvrtcGetProgramLog(program, log)
            raise RuntimeError(log.value.decode(errors="replace"))
        _ok(nv.nvrtcGetPTXSize(program, ct.byref(n)))
        ptx = ct.create_string_buffer(n.value)
        _ok(nv.nvrtcGetPTX(program, ptx))
    finally:
        nv.nvrtcDestroyProgram(ct.byref(program))
    module, kernel = ct.c_void_p(), ct.c_void_p()
    _ok(driver.cuModuleLoadData(ct.byref(module), ptx))
    _ok(driver.cuModuleGetFunction(ct.byref(kernel), module, b"residual_norm"))
    return driver, module, kernel


def make_norm(device, dtype):
    def plain(x, add, weight, eps):
        residual = x if add is None else x + add
        norm = torch.rsqrt(residual.square().mean(dim=-1, keepdim=True) + eps)
        return residual, (residual * norm * weight).to(dtype)

    plain.fused = False
    if device.type != "cuda" or dtype not in (torch.float16, torch.float32):
        return plain
    index = device.index if device.index is not None else torch.cuda.current_device()
    try:
        driver, _, kernel = _load(index, dtype == torch.float16)
    except (OSError, RuntimeError, AttributeError) as err:
        warnings.warn(f"Using PyTorch RMSNorm. {err}", stacklevel=2)
        return plain

    def fused(x, add, weight, eps):
        if (x.shape[-1] != 256 or x.dtype != torch.float32 or not x.is_contiguous()
                or x.device.index != index or x.device.type != "cuda"
                or weight.dtype != torch.float32 or weight.device != x.device
                or weight.numel() != 256 or not weight.is_contiguous()
                or (add is not None and (add.dtype != dtype or not add.is_contiguous()
                                         or add.shape != x.shape or add.device != x.device))):
            return plain(x, add, weight, eps)
        rows = x.numel() // 256
        residual = x if add is None else torch.empty_like(x)
        norm = torch.empty_like(x, dtype=dtype)
        args = [ct.c_void_p(t.data_ptr() if t is not None else 0)
                for t in (x, add, weight, residual if add is not None else None, norm)]
        args.extend([ct.c_float(eps), ct.c_int(rows)])
        ptrs = (ct.c_void_p * len(args))(*(ct.addressof(a) for a in args))
        stream = ct.c_void_p(torch.cuda.current_stream(index).cuda_stream)
        _ok(driver.cuLaunchKernel(kernel, (rows + 3)//4, 1, 1, 128, 1, 1, 0, stream, ptrs, None))
        return residual, norm

    fused.fused = True
    return fused
