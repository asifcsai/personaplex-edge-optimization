import time, torch
from moshi.models import loaders, LMGen

def bench(ctx):
    m = loaders.get_moshi_lm('model_bnb_4bit.pt', device='cuda',
                             quantize_4bit=True, context=ctx)
    m.eval()
    g = LMGen(m, device='cuda', temp=0.8, temp_text=0.7)
    d = torch.zeros((1, 8, 1), dtype=torch.long, device='cuda')
    with torch.no_grad(), g.streaming(1):
        for _ in range(30):
            g.step(d)
    torch.cuda.synchronize()
    t = []
    with torch.no_grad(), g.streaming(1):
        for _ in range(100):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            g.step(d)
            torch.cuda.synchronize(); t.append((time.perf_counter()-t0)*1000)
    s = sorted(t)
    mean, p50 = sum(s)/len(s), s[len(s)//2]
    print(f"  context={str(ctx):>5}  mean {mean:6.2f} ms  p50 {p50:6.2f} ms  RTF {mean/80:.2f}x")
    del g, m
    torch.cuda.empty_cache()
    return mean

print("Benchmarking LM step at different context lengths...")
a = bench(3000)
b = bench(750)
c = bench(375)
print(f"\n  3000 -> 750 saves {a-b:.2f} ms")
print(f"  3000 -> 375 saves {a-c:.2f} ms")
print("\n  NOTE: LM only, excludes Mimi/Opus/WebSocket (~35 ms)")
