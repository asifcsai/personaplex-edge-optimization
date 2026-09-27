import time, torch
from moshi.models import loaders, LMGen

def bench(nq):
    m = loaders.get_moshi_lm('model_bnb_4bit.pt', device='cuda',
                             quantize_4bit=True, context=750)
    m.eval()
    g = LMGen(m, device='cuda', temp=0.8, temp_text=0.7, num_depformer_steps=nq)
    d = torch.zeros((1, 8, 1), dtype=torch.long, device='cuda')
    with torch.no_grad(), g.streaming(1):
        for _ in range(30): g.step(d)
    torch.cuda.synchronize()
    t=[]
    with torch.no_grad(), g.streaming(1):
        for _ in range(100):
            torch.cuda.synchronize(); t0=time.perf_counter()
            g.step(d)
            torch.cuda.synchronize(); t.append((time.perf_counter()-t0)*1000)
    s=sorted(t); mean=sum(s)/len(s)
    print(f"  codebooks={nq}  mean {mean:6.2f} ms  p50 {s[len(s)//2]:6.2f} ms  RTF {mean/80:.2f}x")
    del g, m; torch.cuda.empty_cache()
    return mean

for n in (8, 6, 4):
    bench(n)
print("\n  LM only, excludes Mimi/Opus (~35 ms)")
