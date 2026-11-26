"""v5: v4 + review-metadata features for products that already have known reviews.

Reviews carry a timestamp and a rating. Reviews of the same product are written in the same period, so
for a candidate product with known (training) reviews we compare the query's review dates with the dates
of the product's known reviews:
  time  = -log(1 + |median(query days) - median(known days)|)
  rating = -|mean(query ratings) - mean(known ratings)|
Both are z-scored over the candidates that have known reviews and are 0 for products without reviews.
Train and test review dates follow the same distribution (random split), so valB (3/2 split of a held-out
instance) is a faithful simulation. Weights are tuned on mean(valA, valB) as before.
"""
import argparse
import itertools

import numpy as np

from common import OUTPUT_DIR, load_data, set_seed, split_train_val, write_submission
from dedup import dual_softmax
from retrieve import zscore
from v3_rank import stage1_score as v3_stage1
from v4 import DEPTH, recall10, stage1_score

DAY = 8.64e7


def review_meta(x, sub=None):
    revs = [r for i, r in enumerate(x["reviews"]) if sub is None or i in sub]
    return np.median([r["timestamp"] / DAY for r in revs]), np.mean([r["rating"] for r in revs])


def meta_features(cand, queries, known):
    """cand: (n, k) candidate indices; queries: list of (day, rating); known: {item_idx: (day, rating)}."""
    t = np.full(cand.shape, np.nan, np.float32)
    r = np.full(cand.shape, np.nan, np.float32)
    for i, (qd, qr) in enumerate(queries):
        for j, c in enumerate(cand[i]):
            k = known.get(int(c))
            if k is not None:
                t[i, j] = -np.log1p(abs(qd - k[0]))
                r[i, j] = -abs(qr - k[1])
    return t, r


def bonus_z(x):
    m = np.isfinite(x)
    mu = np.nanmean(np.where(m, x, np.nan))
    sd = np.nanstd(np.where(m, x, np.nan)) + 1e-6
    return np.where(m, (x - mu) / sd, 0.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="v4", choices=["v3", "v4"])
    args = parser.parse_args()
    set_seed()
    catalog, train, test = load_data()
    tr, va = split_train_val(train)
    ids = [c["item_id"] for c in catalog]
    id2idx = {x: i for i, x in enumerate(ids)}
    gold = np.array([id2idx[x["item_id"]] for x in va])

    known_a = {id2idx[x["item_id"]]: review_meta(x) for x in tr}
    known_b = dict(known_a)
    for x in va:
        known_b[id2idx[x["item_id"]]] = review_meta(x, [3, 4])
    known_t = {id2idx[x["item_id"]]: review_meta(x) for x in train}
    splits = {"valA": (known_a, [review_meta(x) for x in va]),
              "valB": (known_b, [review_meta(x, [0, 1, 2]) for x in va]),
              "test": (known_t, [review_meta(x) for x in test])}

    wb, bb = 0.5, 0.25  # v4 stage-1 weights (tuned in v4.py)
    res = {}
    for s, (known, qmeta) in splits.items():
        idx, feat = np.load(OUTPUT_DIR / f"{args.base}_{s}_cand.npy"), np.load(OUTPUT_DIR / f"{args.base}_{s}_feat.npy")
        has = np.isin(idx, list(known))
        if args.base == "v4":
            s1 = stage1_score(feat, has, wb, bb)
        else:
            s1 = v3_stage1(feat, has)
            s1 = np.where(np.isfinite(s1), s1, s1[np.isfinite(s1)].min())
        order = np.argsort(-s1, 1)[:, :DEPTH]
        idx, s1 = np.take_along_axis(idx, order, 1), np.take_along_axis(s1, order, 1)
        if args.base == "v4":
            ce1, ce2 = np.load(OUTPUT_DIR / f"v4_ce_meta_{s}.npy"), np.load(OUTPUT_DIR / f"v4_ce_rev_{s}.npy")
        else:
            ce1 = np.load(OUTPUT_DIR / f"v3_ce_{s}_reranker_listwise_L12.npy")
            ce2 = np.load(OUTPUT_DIR / f"v3rev_ce_{s}_reranker_rev2_L12.npy")
        t, r = meta_features(idx, qmeta, known)
        res[s] = (idx, zscore(s1), zscore(ce1), zscore(ce2), bonus_z(t), bonus_z(r))

    def fused(s, w):
        idx, *f = res[s]
        return idx, sum(wi * fi for wi, fi in zip(w, f))

    grid = itertools.product([0.25, 0.5, 0.75, 1.0], [0, 0.25, 0.5, 1.0], [0, 0.25, 0.5, 1.0],
                             [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0], [0, 0.1, 0.25])
    best = (None, -1)
    for w in grid:
        if w[1] == 0 and w[2] == 0:
            continue
        r = [recall10(*fused(s, w), gold) for s in ("valA", "valB")]
        if np.mean(r) > best[1]:
            best = (w, np.mean(r), *r)
    w = best[0]
    print(f"[VAL] lam,c_meta,c_rev,c_time,c_rating={w}: valA={best[2]:.4f} valB={best[3]:.4f} "
          f"mean={best[1]:.4f}", flush=True)
    w0 = (w[0], w[1], w[2], 0, 0)
    print("[VAL] same weights without metadata features:",
          [round(recall10(*fused(s, w0), gold), 4) for s in ("valA", "valB")], flush=True)

    idx, sc = fused("test", w)
    top = np.take_along_axis(idx, np.argsort(-dual_softmax(idx, sc, 1.0, 2.0), 1)[:, :10], 1)
    print("Saved", write_submission([x["query_id"] for x in test], [[ids[j] for j in r] for r in top],
                                    name=f"v5{args.base}_dual"))


if __name__ == "__main__":
    main()
