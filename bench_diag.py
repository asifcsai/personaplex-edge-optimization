"""
PersonaPlex Jetson diagnostic.

Answers: are we bandwidth-bound (model too big) or overhead-bound
(bad kernels / launch overhead)? Those need opposite fixes.

Usage:
    python bench_diag.py                    # default path
    NO_CUDA_GRAPH=1 python bench_diag.py    # graphs disabled, for A/B
"""

import os
import time

import torch
from moshi.models import LMGen, loaders

CHECKPOINT = "model_bnb_4bit.pt"
STEPS = 100
WARMUP = 30          # 5 is not enough if compile/graphs are active
BUDGET_MS = 80.0     # 12.5 Hz frame rate

device = "cuda"
print(f"NO_CUDA_GRAPH = {os.environ.get('NO_CUDA_GRAPH', '<unset>')}")

print("Loading model...")
moshi = loaders.get_moshi_lm(CHECKPOINT, device=device, quantize_4bit=True)
moshi.eval()
lm_gen = LMGen(moshi, device=device, temp=0.8, temp_text=0.7)

dummy = torch.zeros((1, 8, 1), dtype=torch.long, device=device)


def run(n):
    times = []
    with torch.no_grad(), lm_gen.streaming(1):
        for _ in range(n):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            lm_gen.step(dummy)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
    return times


# ---------------------------------------------------------------- warmup
print(f"Warming up ({WARMUP} steps)...")
w = run(WARMUP)
print(f"  first step {w[0]:.1f} ms -> last step {w[-1]:.1f} ms")
if w[0] > 3 * w[-1]:
    print("  (large drop = compile or graph capture happened during warmup)")

# ------------------------------------------------------------- benchmark
print(f"Timing {STEPS} steps...")
t = sorted(run(STEPS))
avg = sum(t) / len(t)
p50, p90 = t[len(t) // 2], t[int(len(t) * 0.9)]

print("\n" + "=" * 52)
print(f"  mean {avg:7.2f} ms   p50 {p50:7.2f} ms   p90 {p90:7.2f} ms")
print(f"  budget 80 ms  ->  RTF {avg / BUDGET_MS:.2f}x "
      f"({'PASS' if avg < BUDGET_MS else 'FAIL'})")
print("  NOTE: excludes Mimi encode/decode. True frame cost is higher.")
print("=" * 52)

# ---------------------------------------------- CPU-bound vs GPU-bound
# If wall time per step far exceeds summed GPU kernel time, the GPU is
# idling while the CPU dispatches -> launch-bound -> CUDA graphs are the fix.
from torch.profiler import ProfilerActivity, profile

print("\nProfiling 20 steps...")
with torch.no_grad(), lm_gen.streaming(1):
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(20):
            lm_gen.step(dummy)
        torch.cuda.synchronize()

ka = prof.key_averages()
total_cuda_us = sum(e.self_device_time_total for e in ka)
gpu_ms_per_step = total_cuda_us / 1000 / 20

print(f"\n  GPU busy   {gpu_ms_per_step:6.2f} ms/step")
print(f"  wall clock {avg:6.2f} ms/step")
print(f"  GPU utilisation {100 * gpu_ms_per_step / avg:.0f}%")
if gpu_ms_per_step < 0.6 * avg:
    print("  >> LAUNCH-BOUND. GPU is idle waiting on the CPU.")
    print("     Fix = CUDA graphs. Shrinking the model will NOT help.")
else:
    print("  >> GPU-BOUND. Check the kernel table below:")
    print("     bnb dequant kernels on top = bad quant path, try bf16/INT8.")
    print("     gemm/gemv on top           = genuinely bandwidth-limited.")

print("\nTop kernels by GPU time:")
print(ka.table(sort_by="self_cuda_time_total", row_limit=20))