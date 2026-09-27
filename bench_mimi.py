import time, torch
from moshi.models import loaders
from huggingface_hub import hf_hub_download

dev = 'cuda'
w = hf_hub_download('nvidia/personaplex-7b-v1', loaders.MIMI_NAME)
mimi = loaders.get_mimi(w, dev)
mimi.set_num_codebooks(8)

pcm = torch.zeros(1, 1, 1920, device=dev)          # one 80 ms frame @ 24 kHz
codes = torch.zeros(1, 8, 1, dtype=torch.long, device=dev)

def timeit(fn, n=200):
    with torch.no_grad():
        for _ in range(30): fn()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(n): fn()
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000

with torch.no_grad(), mimi.streaming(1):
    enc = timeit(lambda: mimi.encode(pcm))
    dec = timeit(lambda: mimi.decode(codes))

print(f"\n  mimi.encode  {enc:6.2f} ms/frame")
print(f"  mimi.decode  {dec:6.2f} ms/frame")
print(f"  one pass     {enc+dec:6.2f} ms")
print(f"  TWO passes   {2*(enc+dec):6.2f} ms   <- what the server runs now")
print(f"\n  removing other_mimi would save {enc+dec:6.2f} ms/frame")
