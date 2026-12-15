"""Use the precomputed DeBERTa-v3-large re-ranker scores instead of re-training on a 24 GB GPU (run.sh step 7).

precomputed/big_{meta,rev}_{v7,v8}_{split}.npz hold, for every query, the 50 re-ranked catalog indices and their
scores from our run. They are mapped onto the current top-50 pools, so they stay valid when GPU non-determinism
changes a few pool members; a candidate without a precomputed score gets the lowest score of its query.
Usage (from the repository root): python scripts/use_precomputed.py
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT, PRE = ROOT / "outputs", ROOT / "precomputed"

for f in sorted(PRE.glob("big_*.npz")):
    m, p, s = f.stem.split("_")[1:]
    d = np.load(f)
    pool = np.take_along_axis(np.load(OUT / f"{p}_{s}_cand.npy"), np.load(OUT / f"{p}_{s}_top.npy"), 1)[:, :50]
    out = np.empty(pool.shape, np.float32)
    hit = 0
    for q in range(len(pool)):
        sc = dict(zip(d["item"][q].tolist(), d["score"][q].tolist()))
        lo = min(sc.values())
        out[q] = [sc.get(i, lo) for i in pool[q].tolist()]
        hit += sum(i in sc for i in pool[q].tolist())
    np.save(OUT / f"big_{m}_{p}_{s}.npy", out)
    print(f"{f.stem}: {hit / pool.size:.4f} of pool pairs matched")
