# Offline APC estimate: vLLM-style block-hash chain, LRU eviction, requests served in order.
import sys
from collections import OrderedDict
sys.path.insert(0, '.')
from transformers import AutoTokenizer
from bench.prompts import build_prompts
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-30B-A3B-Instruct-2507")
B = 16
for ds in ["musique", "wikimqa"]:
    for wl in ["extended", "extended_top12"]:
        try: P = build_prompts(tok, ds, wl)[:3000]
        except FileNotFoundError: continue
        for pool in [38480, 88576, 117664]:
            cap = pool // B; lru = OrderedDict(); hit = tot = 0
            for ids in P:
                h = None; n_full = len(ids) // B; got = 0; miss = False; keys = []
                for b in range(n_full):
                    h = hash((h, tuple(ids[b*B:(b+1)*B]))); keys.append(h)
                    if not miss and h in lru: got += 1; lru.move_to_end(h)
                    else: miss = True
                hit += min(got*B, len(ids)-1); tot += len(ids)
                for k in keys:
                    lru[k] = 1; lru.move_to_end(k)
                    while len(lru) > cap: lru.popitem(last=False)
            print(f"{ds:8s} {wl:15s} n={len(P)} prompt_avg={tot/len(P):.0f} pool={pool:6d} APC hit={100*hit/tot:.1f}%")
