"""Hit rate of the cbe store vs the LMCache store on the Fig. 14 extended workload (offline, no GPU, no model).

Why: the first cbe store (2026-10-19) cut RAM and disk into slots of 512 tokens per chunk, while LMCache allocates each
segment at its own size; with the same capacity cbe held fewer chunks, so the chunk hit rates measured on the LMCache
path (archive/lmcache_proto/reports/p2a.md §5, §5c, §10b) did not carry over. The store now (2026-10-22) gives each chunk one exact-size
set of rows of the CPU pool (cbe.store.Arena: one range by first fit, else <= 8 extents; whole-chunk LRU eviction
until it fits) and exact-size disk files. This script compares, with the real token length of every chunk:
  LMCache exact   n x 96 KiB per chunk, LRU by bytes (no fragmentation: the model of LMCache)
  cbe slots S     ceil(n / S) x S x 96 KiB (the first cbe store, S = 512)
  cbe arena       the cbe.store.Arena allocator itself, with the eviction loop of cbe.store.Store._alloc

Model (OUR CHOICES):
  - chunks touched in request order, as bench/sim_store.py; chunk tokens = len(tokenizer(text)) (the in-prompt segment
    may differ by a few tokens at its borders); 96 KiB per token (FP16 KV, CLAUDE.md);
  - CPU 24 GiB: hit = chunk in the CPU tier;
  - CPU 16 GiB + disk 200 GiB (write-through: every stored chunk is on disk, LRU by bytes): hit = chunk on disk;
    "from RAM" = share of hit chunks also in the CPU tier (no disk read); a hit read from disk enters the CPU tier;
  - windows: the store starts empty at request 0, rate k covers [1000 + 1000k, 2000 + 1000k) (bench/serve2a.py M3).
Check: the LMCache rows are compared with the hit rates measured on the LMCache path (MEASURED).

    .venv/bin/python bench/sim_cbe_store.py > results/sim_cbe_store_2026-10-22.txt
"""
import collections
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cbe.store import Arena  # noqa: E402

TOKENIZER = "Qwen/Qwen3-30B-A3B-Instruct-2507"
TOKEN_BYTES = 96 * 1024
GIB = 1 << 30
RATES = (0.6, 0.9, 1.2, 1.5)
# chunk hit measured on the LMCache path (p2a.md §5 / §5c: CPU 24 GB, G8 `-st` for 2Wiki; §10b: CPU 16 + disk 200 GiB)
MEASURED = {("musique", "ram"): (23.6, 25.1, 22.5, 26.2), ("wikimqa", "ram"): (61.6,) * 4,
            ("musique", "disk"): (84.0, 92.3, 95.2, 97.1), ("wikimqa", "disk"): (90.1, 95.3, 97.6, 98.8)}


class Tier:
    """One LRU tier holding whole chunks; policy 'exact' / ('slot', S) count tokens, 'arena' places ranges."""

    def __init__(self, cap_tok, ntok, policy):
        self.cap, self.ntok, self.policy = cap_tok, ntok, policy
        self.lru, self.used = collections.OrderedDict(), 0
        self.arena = Arena(cap_tok) if policy == "arena" else None
        self.extents = []   # extents per placed chunk (copies per layer = 2 x extents)

    def size(self, c):
        n = self.ntok[c]
        return math.ceil(n / self.policy[1]) * self.policy[1] if isinstance(self.policy, tuple) else n

    def __contains__(self, c):
        return c in self.lru

    def touch(self, c):
        if c in self.lru:
            self.lru.move_to_end(c)
            return
        n = self.size(c)
        if self.arena is not None:
            while (ext := self.arena.alloc(n)) is None:
                self.arena.free(self.lru.popitem(last=False)[1])
            self.lru[c] = ext
            self.extents.append(len(ext))
            return
        self.lru[c] = n
        self.used += n
        while self.used > self.cap:
            self.used -= self.lru.popitem(last=False)[1]


def simulate(reqs, ntok, cpu_tok, cpu_policy, disk_tok, windows):
    cpu = Tier(cpu_tok, ntok, cpu_policy)
    disk = Tier(disk_tok, ntok, "exact") if disk_tok else None
    hit = {w: [0, 0, 0] for w in windows}   # hits, chunks, hits already in RAM
    for i, cs in enumerate(reqs[:max(hi for _, hi in windows)]):
        for w in windows:
            if w[0] <= i < w[1]:
                for c in cs:
                    h = c in (disk if disk else cpu)
                    hit[w][0] += h
                    hit[w][1] += 1
                    hit[w][2] += h and c in cpu
        for c in cs:
            cpu.touch(c)
            if disk:
                disk.touch(c)
    if cpu.extents:
        ex = cpu.extents
        print(f"      [arena] chunks placed {len(ex)}: one extent {100.0 * ex.count(1) / len(ex):.1f}%, "
              f"mean {sum(ex) / len(ex):.2f}, max {max(ex)}")
    return [(100.0 * a / t, 100.0 * r / max(a, 1)) for a, t, r in (hit[w] for w in windows)]


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    windows = [(1000 + 1000 * k, 2000 + 1000 * k) for k in range(len(RATES))]
    print(__doc__.split("\n\n    ")[0])
    # GiB, as both stores count it: LMCache max_local_cpu_size * 1024**3 (LMC local_cpu_backend.py:933),
    # cbe cpu_gb * (1 << 30) (cbe/connector.py get_store); the 2a runs set 24 (CPU only) and 16 + 200 (disk)
    stores = (("ram", "CPU 24 GiB", 24 * GIB // TOKEN_BYTES, 0),
              ("disk", "CPU 16 GiB + disk 200 GiB", 16 * GIB // TOKEN_BYTES, 200 * GIB // TOKEN_BYTES))
    policies = (("LMCache exact", "exact"), ("cbe slots 512", ("slot", 512)), ("cbe arena", "arena"))
    for ds in ("musique", "wikimqa"):
        texts = [json.loads(l)["text"] for l in open(ROOT / "data/workload" / ds / "chunks.jsonl")]
        ntok = [len(tok.encode(t, add_special_tokens=False)) for t in texts]
        reqs = [json.loads(l)["chunk_ids"] for l in open(ROOT / "data/workload" / ds / "extended.jsonl")]
        used = sorted({c for r in reqs[:windows[-1][1]] for c in r})
        n_used = [ntok[c] for c in used]
        print(f"\n{ds}: {len(used)} chunks in requests [0, {windows[-1][1]}); tokens/chunk mean "
              f"{sum(n_used) / len(n_used):.0f}, max {max(n_used)}; exact {sum(n_used) * TOKEN_BYTES / GIB:.0f} GiB, "
              f"slots of 512 {sum(math.ceil(n / 512) * 512 for n in n_used) * TOKEN_BYTES / GIB:.0f} GiB")
        print(f"  {'store':26s} {'policy':16s} chunk hit %  " + " ".join(f"{'@' + str(r):>6s}" for r in RATES)
              + "    hits from RAM %  " + " ".join(f"{'@' + str(r):>6s}" for r in RATES))
        for key, name, cpu_tok, disk_tok in stores:
            m = MEASURED[(ds, key)]
            note = "  (one number for all rates, p2a.md §5c)" if (ds, key) == ("wikimqa", "ram") else ""
            print(f"  {name:26s} {'measured (LMC)':16s} {'':12s} " + " ".join(f"{x:6.1f}" for x in m) + note)
            for pname, pol in policies:
                res = simulate(reqs, ntok, cpu_tok, pol, disk_tok, windows)
                ram = ("    " + " " * 17 + " ".join(f"{r:6.1f}" for _, r in res)) if disk_tok else ""
                print(f"  {'':26s} {pname:16s} {'':12s} " + " ".join(f"{h:6.1f}" for h, _ in res) + ram)


if __name__ == "__main__":
    main()
