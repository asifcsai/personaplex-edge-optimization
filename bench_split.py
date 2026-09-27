"""
Two decisive tests for PersonaPlex on Jetson.

  TEST 1  Is bitsandbytes NF4 actually faster than bf16 at batch 1?
          If not, the whole quantization strategy is backwards.

  TEST 2  Split the 92 ms frame across the three CUDA-graphed regions:
          forward_codes / forward_embeddings / depformer_step.
          Tells you where to spend effort.

Run:  python bench_split.py
"""

import time

import torch
import torch.nn as nn

device = "cuda"
torch.backends.cudnn.benchmark = True


# ===================================================================
# TEST 1 -- NF4 vs bf16 at batch size 1
# ===================================================================
def time_linear(layer, dim, iters=500):
    x = torch.randn(1, 1, dim, device=device, dtype=torch.float16)
    with torch.no_grad():
        for _ in range(50):
            layer(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            layer(x)
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6  # microseconds


print("=" * 62)
print("TEST 1: NF4 vs bf16 linear, batch=1 (decode regime)")
print("=" * 62)

try:
    import bitsandbytes as bnb

    for dim in (4096, 11008):
        ref = nn.Linear(4096, dim, bias=False).to(device).half()
        us_bf16 = time_linear(ref, 4096)

        q = bnb.nn.Linear4bit(
            4096, dim, bias=False,
            compute_dtype=torch.float16,
            quant_type="nf4",
        )
        q.weight = bnb.nn.Params4bit(ref.weight.data, requires_grad=False,
                                     quant_type="nf4")
        q = q.to(device)
        us_nf4 = time_linear(q, 4096)

        bytes_bf16 = 4096 * dim * 2
        print(f"\n  [4096 x {dim}]")
        print(f"    bf16 {us_bf16:8.1f} us   "
              f"({bytes_bf16 / us_bf16 / 1e3:6.1f} GB/s effective)")
        print(f"    nf4  {us_nf4:8.1f} us   "
              f"speedup {us_bf16 / us_nf4:.2f}x")
        if us_nf4 > us_bf16:
            print("    >> NF4 IS SLOWER. Unfused dequant path. "
                  "Use bf16 or INT8 instead.")
except Exception as e:
    print(f"  skipped: {e}")


# ===================================================================
# TEST 2 -- split the frame across the three graphed regions
# ===================================================================
print("\n" + "=" * 62)
print("TEST 2: per-region breakdown of the frame")
print("=" * 62)

from moshi.models import LMGen, loaders
from moshi.utils.compile import CUDAGraphed

# Wrap CUDAGraphed.__call__ so every graphed region is timed with
# CUDA events (no host sync inside the loop -> does not perturb timing).
_orig_call = CUDAGraphed.__call__
_events = []


def _fname(self):
    f = getattr(self, "func", None) or getattr(self, "_func", None) \
        or getattr(self, "fn", None)
    return getattr(f, "__name__", f.__class__.__name__ if f else "unknown")


def _timed_call(self, *a, **k):
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    out = _orig_call(self, *a, **k)
    e.record()
    _events.append((_fname(self), s, e))
    return out


CUDAGraphed.__call__ = _timed_call

print("Loading model...")
moshi = loaders.get_moshi_lm("model_bnb_4bit.pt", device=device,
                             quantize_4bit=True)
moshi.eval()
lm_gen = LMGen(moshi, device=device, temp=0.8, temp_text=0.7)
dummy = torch.zeros((1, 8, 1), dtype=torch.long, device=device)

print("Warmup (30 steps)...")
with torch.no_grad(), lm_gen.streaming(1):
    for _ in range(30):
        lm_gen.step(dummy)
torch.cuda.synchronize()

_events.clear()
STEPS = 100
print(f"Timing {STEPS} steps...")
wall = []
with torch.no_grad(), lm_gen.streaming(1):
    for _ in range(STEPS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lm_gen.step(dummy)
        torch.cuda.synchronize()
        wall.append((time.perf_counter() - t0) * 1000)

torch.cuda.synchronize()
agg = {}
for name, s, e in _events:
    agg.setdefault(name, []).append(s.elapsed_time(e))

mean_wall = sum(wall) / len(wall)
p50_wall = sorted(wall)[len(wall) // 2]

print(f"\n  wall clock   mean {mean_wall:6.2f} ms   p50 {p50_wall:6.2f} ms\n")
accounted = 0.0
for name, v in sorted(agg.items(), key=lambda kv: -sum(kv[1])):
    per_step = sum(v) / STEPS
    accounted += per_step
    print(f"  {name:22s} {per_step:6.2f} ms/step   "
          f"({len(v) / STEPS:4.1f} calls/step)  "
          f"{100 * per_step / mean_wall:4.1f}%")

print(f"  {'-' * 56}")
print(f"  {'accounted':22s} {accounted:6.2f} ms")
print(f"  {'eager glue + sync':22s} {mean_wall - accounted:6.2f} ms")
print("\n  depformer dominant  -> quantize it (it is bf16) or cut codebooks 8->4")
print("  main dominant       -> backbone bandwidth; check TEST 1 result")
print("  glue dominant       -> .item() D2H syncs in the sampling path")