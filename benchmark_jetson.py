import time
import torch
from moshi.models import loaders, LMGen

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load model weights
print("Loading Moshi model...")
checkpoint = "model_bnb_4bit.pt"

# The fork uses --quantize-4bit flag in server, so we load accordingly.
moshi = loaders.get_moshi_lm(checkpoint, device=device, quantize_4bit=True)
moshi.eval()

# Initialize generator (Fix: added device=device)
lm_gen = LMGen(moshi, device=device, temp=0.8, temp_text=0.7)

print("Warming up hardware...")
dummy_code = torch.zeros((1, 8, 1), dtype=torch.long, device=device) 

with torch.no_grad(), lm_gen.streaming(1):
    for _ in range(5):
        _ = lm_gen.step(dummy_code)

STEPS = 100
step_times = []

print(f"Running benchmark over {STEPS} steps...")
with torch.no_grad(), lm_gen.streaming(1):
    for _ in range(STEPS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        
        _ = lm_gen.step(dummy_code)
        
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        step_times.append((t1 - t0) * 1000)

avg_step_ms = sum(step_times) / len(step_times)
steps_per_sec = 1000 / avg_step_ms
rtf = avg_step_ms / 80.0

print("\n" + "="*45)
print(f"Average Step Latency: {avg_step_ms:.2f} ms (Budget: 80 ms)")
print(f"Throughput:           {steps_per_sec:.2f} steps/s (Target: 12.5 steps/s)")
print(f"Real-Time Factor:     {rtf:.2f}x")
if rtf > 1.0:
    print("Result: FAILS Real-Time (Model is running too slow)")
else:
    print("Result: PASSES Real-Time (Model is fast enough)")
print("="*45)
