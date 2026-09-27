import time, torch, torch.nn as nn
import bitsandbytes as bnb
from moshi.models import loaders, LMGen

CKPT, DEV = 'model_bnb_4bit.pt', 'cuda'
MIN_PARAMS = 500_000   # NF4 loses to bf16 on small matrices

def parent_of(root, dotted):
    parts = dotted.split('.')
    o = root
    for p in parts[:-1]:
        o = getattr(o, p)
    return o, parts[-1]

def quantize_depformer(model, min_params=MIN_PARAMS):
    targets = [(n, m) for n, m in model.named_modules()
               if 'depformer' in n and isinstance(m, nn.Linear) and 'self_attn' not in n]
    print(f"\n  {len(targets)} Linear layers under 'depformer':")
    for n, m in targets[:12]:
        tag = 'quantize' if m.weight.numel() >= min_params else 'skip'
        print(f"    {n:50s} {tuple(m.weight.shape)}  {tag}")
    if len(targets) > 12:
        print(f"    ... and {len(targets)-12} more")

    done = skip = fail = 0
    nbytes = 0
    for n, lin in targets:
        if lin.weight.numel() < min_params:
            skip += 1
            continue
        try:
            par, attr = parent_of(model, n)
            w = lin.weight.data
            nbytes += w.numel() * w.element_size()
            q = bnb.nn.Linear4bit(lin.in_features, lin.out_features,
                                  bias=lin.bias is not None,
                                  compute_dtype=torch.bfloat16,
                                  quant_type='nf4')
            q.weight = bnb.nn.Params4bit(w.clone().cpu(),
                                         requires_grad=False, quant_type='nf4')
            if lin.bias is not None:
                q.bias = nn.Parameter(lin.bias.data.clone(), requires_grad=False)
            setattr(par, attr, q.to(w.device))
            done += 1
        except Exception as e:
            fail += 1
            print(f"    !! {n}: {e}")
    print(f"\n  converted {done}, skipped {skip}, failed {fail}")
    print(f"  {nbytes/1e6:.0f} MB bf16 -> ~{nbytes/4/1e6:.0f} MB nf4")
    torch.cuda.empty_cache()
    return done

def bench(model, label):
    g = LMGen(model, device=DEV, temp=0.8, temp_text=0.7)
    d = torch.zeros((1, 8, 1), dtype=torch.long, device=DEV)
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
    s = sorted(t); mean, p50 = sum(s)/len(s), s[len(s)//2]
    print(f"  {label:10s} mean {mean:6.2f} ms  p50 {p50:6.2f} ms  RTF {mean/80:.2f}x")
    del g; torch.cuda.empty_cache()
    return mean, p50

print("Loading (context=750)...")
model = loaders.get_moshi_lm(CKPT, device=DEV, quantize_4bit=True, context=750)
model.eval()
print("\nBASELINE (depformer bf16)")
bm, bp = bench(model, 'before')

print("\n" + "="*60)
n = quantize_depformer(model)
if n:
    print("\nAFTER (depformer nf4)")
    qm, qp = bench(model, 'after')
    print("\n" + "="*60)
    print(f"  mean {bm:6.2f} -> {qm:6.2f} ms   saved {bm-qm:5.2f} ms")
    print(f"  p50  {bp:6.2f} -> {qp:6.2f} ms   saved {bp-qp:5.2f} ms")
    print(f"  RTF  {bm/80:.2f}x -> {qm/80:.2f}x")
    if qm > bm:
        print("  !! SLOWER - raise MIN_PARAMS and retry")
    print("  NOTE: LM only, excludes Mimi/Opus (~35 ms)")
else:
    print("  Nothing converted - check layer names above")
