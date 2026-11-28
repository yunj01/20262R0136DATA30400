"""v6 step 1: time-aware candidate generation + cross-encoder scores for the re-ranking pool.

Candidate pool per query (N_POOL = 130):
  top-100 by 0.25 z(bm25_meta) + z(dense_gcn)                       (v4 candidates)
  + products from top-100 by the same score + WT_CAND * z(time)      (time-aware: products with known reviews
                                                                      written in the same period as the query)
Stage-1 score = v4 stage-1 + wt * z(time); the top-DEPTH are scored by the metadata (L12) and
review-aware (rev2) cross-encoders. Cross-encoder scores already computed in v4 are reused.
The learned fusion (LambdaRank) is in v6_ltr.py.
"""
import argparse
import itertools

import numpy as np
import torch

from bm25 import topk_indices
from common import OUTPUT_DIR, ROOT, SEED, load_data, set_seed, split_train_val
from dense import DEVICE, encode
from rerank import QUERY_MAX_WORDS, load_reranker
from rerank_rev import cap_reviews, item_side, query_side
from retrieve import zscore
from text import item_text, query_text, review_texts
from v3_features import merge_topk, reviews_query, reviews_query_trunc
from v4 import CHUNK, DEPTH, HUB, N_CAND, Stage1, recall10, review_bonus, stage1_score
from v5 import DAY, bonus_z, meta_features, review_meta

N_POOL, WT_CAND = 130, 1.0
PREFIX = "v6"


def time_z(qday, kday):
    """qday: (n,), kday: (n_items,) with nan for products without known reviews -> per-row z, 0 if unknown."""
    t = -torch.log1p((qday[:, None] - kday[None, :]).abs())
    m = torch.isfinite(t)
    tm = torch.where(m, t, torch.zeros_like(t))
    cnt = m.sum(1, keepdim=True)
    mu = tm.sum(1, keepdim=True) / cnt
    sd = (torch.where(m, (t - mu) ** 2, torch.zeros_like(t)).sum(1, keepdim=True) / cnt).sqrt() + 1e-6
    return torch.where(m, (t - mu) / sd, torch.zeros_like(t))


def pool_candidates(st, bm25_q, dense_q, qday, kday):
    q_emb = encode(st.enc, dense_q, max_seq_length=384)
    kd = torch.from_numpy(kday).float().to(DEVICE)
    cands, feats = [], []
    for s in range(0, len(bm25_q), CHUNK):
        q = torch.from_numpy(q_emb[s:s + CHUNK]).to(DEVICE)
        dg = (q @ st.h.T - HUB * st.mu[None, :]).float().cpu().numpy()
        bm = st.bm25_meta.score(bm25_q[s:s + CHUNK], binary=False)
        br = st.bm25_rev.score(bm25_q[s:s + CHUNK], binary=False)
        base = 0.25 * zscore(bm) + zscore(dg)
        tz = time_z(torch.from_numpy(qday[s:s + CHUNK]).float().to(DEVICE), kd).cpu().numpy()
        idx = merge_topk(topk_indices(base, N_CAND), topk_indices(base + WT_CAND * tz, N_POOL), N_POOL)
        cands.append(idx)
        feats.append(np.stack([np.take_along_axis(m, idx, 1) for m in (bm, br, dg)], -1))
        print(f"  pool {s + len(idx)}/{len(bm25_q)}", flush=True)
    return np.concatenate(cands), np.concatenate(feats).astype(np.float32)


class PairCache:
    """Cross-encoder scores keyed by (query row, item), seeded from the v4 caches."""

    def __init__(self, path):
        self.path = path
        self.d = dict(np.load(path, allow_pickle=True).item()) if path.exists() else {}

    def seed(self, idx, sc):
        for i in range(len(idx)):
            for j, v in zip(idx[i].tolist(), sc[i].tolist()):
                self.d.setdefault((i, j), v)

    def fill(self, idx, make_pair, model, batch_size=128):
        miss = sorted({(i, j) for i in range(len(idx)) for j in idx[i].tolist()} - self.d.keys())
        print(f"  {len(miss)} new pairs for {self.path.name}", flush=True)
        if miss:
            s = model.predict([make_pair(i, j) for i, j in miss], batch_size=batch_size,
                              show_progress_bar=True, convert_to_numpy=True)
            self.d.update(zip(miss, map(float, s)))
            np.save(self.path, np.array(self.d, dtype=object), allow_pickle=True)
        return np.array([[self.d[(i, j)] for j in row] for i, row in enumerate(idx.tolist())], np.float32)


def main():
    global PREFIX
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="v6")
    parser.add_argument("--encoder", default="biencoder_val_st")
    parser.add_argument("--meta-ce", default="reranker_listwise_L12")
    parser.add_argument("--rev-ce", default="reranker_rev2_L12")
    parser.add_argument("--test-only", default=None, metavar="PREFIX",
                        help="final models: compute the test split only, stage-1 weights taken from PREFIX")
    args = parser.parse_args()
    PREFIX = args.prefix
    set_seed()
    catalog, train, test = load_data()
    tr, va = split_train_val(train)
    ids = [c["item_id"] for c in catalog]
    id2idx = {x: i for i, x in enumerate(ids)}
    gold = np.array([id2idx[x["item_id"]] for x in va])
    n = len(catalog)

    def setup(insts, sub_b=None):
        known = {id2idx[x["item_id"]]: (reviews_query(x), reviews_query_trunc(x)) for x in insts}
        meta = {id2idx[x["item_id"]]: review_meta(x) for x in insts}
        rev = {id2idx[x["item_id"]]: review_texts(x) for x in insts}
        return known, meta, rev

    kA, mA, rA = setup(tr)
    kB, mB, rB = dict(kA), dict(mA), dict(rA)
    for x in va:
        g = id2idx[x["item_id"]]
        kB[g] = (reviews_query(x, [3, 4]), reviews_query_trunc(x, [3, 4]))
        mB[g] = review_meta(x, [3, 4])
        rB[g] = review_texts(x)[3:]
    kT, mT, rT = setup(train)
    splits = {"valA": (kA, mA, rA, va, None), "valB": (kB, mB, rB, va, [0, 1, 2]), "test": (kT, mT, rT, test, None),
              # valA with the same 3-review queries as valB: the two splits then differ only in whether the
              # held-out product has known reviews, so a learned ranker cannot tell them apart (see v6_ltr.py)
              "valA3": (kA, mA, rA, va, [0, 1, 2])}
    if args.test_only:
        splits = {"test": splits["test"]}

    rng = np.random.default_rng(SEED)
    st = None
    pool = {}
    for s, (known, meta, _, insts, sub) in splits.items():
        pc, pf = OUTPUT_DIR / f"{PREFIX}_{s}_cand.npy", OUTPUT_DIR / f"{PREFIX}_{s}_feat.npy"
        if not pc.exists():
            if st is None:
                st = Stage1(catalog, str(ROOT / "models" / args.encoder),
                            [tr[i] for i in rng.choice(len(tr), 3000, replace=False)])
            st.set_known(known)
            kday = np.full(n, np.nan)
            for i, (d, _) in meta.items():
                kday[i] = d
            qday = np.array([review_meta(x, sub)[0] for x in insts])
            c, f = pool_candidates(st, [reviews_query(x, sub) for x in insts],
                                   [reviews_query_trunc(x, sub) for x in insts], qday, kday)
            np.save(pc, c)
            np.save(pf, f)
        pool[s] = (np.load(pc), np.load(pf))
        if s != "test":
            print(f"[VAL] {s} pool Recall@{N_POOL} = {(pool[s][0] == gold[:, None]).any(1).mean():.4f}", flush=True)

    tfeat = {}
    for s, (known, meta, _, insts, sub) in splits.items():
        t, r = meta_features(pool[s][0], [review_meta(x, sub) for x in insts], meta)
        tfeat[s] = (t, r, np.isin(pool[s][0], list(known)))
        np.save(OUTPUT_DIR / f"{PREFIX}_{s}_time.npy", np.stack([t, r], -1))

    def s1(s, wb, bb, wt):
        f = pool[s][1]
        return stage1_score(f, tfeat[s][2], wb, bb) + wt * bonus_z(tfeat[s][0])

    def top_at(s, sc, k):
        o = np.argsort(-sc, 1)[:, :k]
        return (np.take_along_axis(pool[s][0], o, 1) == gold[:, None]).any(1).mean()

    best = (None, -1)
    for wb, bb, wt in [] if args.test_only else itertools.product([0.25, 0.5], [0, 0.25, 0.5], [0.5, 0.75, 1.0, 1.5]):
        r = [top_at(s, s1(s, wb, bb, wt), k) for s in ("valA", "valB") for k in (10, DEPTH)]
        sc = np.mean(r[1::2])  # select for recall@DEPTH: the re-rankers only see the top-DEPTH
        if sc > best[1]:
            best = ((wb, bb, wt), sc, r)
    if args.test_only:
        best = (tuple(np.load(OUTPUT_DIR / f"{args.test_only}_stage1_weights.npy").tolist()), 0, [])
    wb, bb, wt = best[0]
    print(f"[VAL] stage-1 wb={wb} bonus={bb} wt={wt}: A@10/A@{DEPTH}/B@10/B@{DEPTH} = "
          f"{[round(x, 4) for x in best[2]]}", flush=True)
    np.save(OUTPUT_DIR / f"{PREFIX}_stage1_weights.npy", np.array([wb, bb, wt]))

    m_meta = load_reranker(ROOT / "models" / args.meta_ce)
    m_rev = load_reranker(ROOT / "models" / args.rev_ce)
    item_texts = [item_text(c) for c in catalog]
    for s, (known, meta, rev, insts, sub) in splits.items():
        sc = s1(s, wb, bb, wt)
        o = np.argsort(-sc, 1)[:, :DEPTH]
        idx = np.take_along_axis(pool[s][0], o, 1)
        np.save(OUTPUT_DIR / f"{PREFIX}_{s}_top.npy", o)
        q_insts = insts if sub is None else [dict(x, reviews=[x["reviews"][i] for i in sub]) for x in insts]

        # v4 caches: top-DEPTH of v4 stage-1 (wb=0.5, bonus=0.25) over the v4 candidates
        c1 = PairCache(OUTPUT_DIR / f"{PREFIX}_pairs_meta_{s}.npy")
        c2 = PairCache(OUTPUT_DIR / f"{PREFIX}_pairs_rev_{s}.npy")
        if PREFIX == "v6" and (OUTPUT_DIR / f"v4_{s}_cand.npy").exists():  # v4 scores come from the same CEs
            v4c, v4f = np.load(OUTPUT_DIR / f"v4_{s}_cand.npy"), np.load(OUTPUT_DIR / f"v4_{s}_feat.npy")
            v4o = np.argsort(-stage1_score(v4f, np.isin(v4c, list(known)), 0.5, 0.25), 1)[:, :DEPTH]
            v4idx = np.take_along_axis(v4c, v4o, 1)
            c1.seed(v4idx, np.load(OUTPUT_DIR / f"v4_ce_meta_{s}.npy"))
            c2.seed(v4idx, np.load(OUTPUT_DIR / f"v4_ce_rev_{s}.npy"))
        qt = [query_text(x, QUERY_MAX_WORDS) for x in q_insts]
        ce1 = c1.fill(idx, lambda i, j: (qt[i], item_texts[j]), m_meta)
        qs = [query_side(review_texts(x)) for x in q_insts]
        ce2 = c2.fill(idx, lambda i, j: (qs[i], item_side(catalog[j], cap_reviews(rev.get(j)))), m_rev)
        np.save(OUTPUT_DIR / f"{PREFIX}_ce_{s}.npy", np.stack([ce1, ce2], -1))
        if s != "test":
            print(f"[VAL] {s}: CE-meta {recall10(idx, ce1, gold):.4f} | CE-rev {recall10(idx, ce2, gold):.4f}",
                  flush=True)


if __name__ == "__main__":
    main()
