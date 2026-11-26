"""v4 pipeline: GCN-style product embeddings (lectures 13/15) in stage 1.

stage-1 per (query, product):
  bm25_meta : BM25 over product metadata
  bm25_rev  : BM25 over the product's known training reviews (bonus only, as in v3)
  dense_gcn : q . h_item - HUB * mu_item,  h_item = norm(e_meta + A*mean(e_reviews) + B*mean(e_neighbours))
              mu_item = mean similarity of the product to a sample of training queries (hubness correction)
stage-1 score = wb * z(bm25_meta) + z(dense_gcn) + bonus(bm25_rev)  -> top-100 candidates
stage-2: metadata re-ranker (L12) + review-aware re-ranker (rev2), fused with stage-1, dual softmax.
All weights are tuned on mean(valA, valB).
"""
import argparse
import itertools

import numpy as np
import torch
import torch.nn.functional as F

from bm25 import BM25, topk_indices
from common import OUTPUT_DIR, ROOT, SEED, load_data, set_seed, split_train_val, write_submission
from dedup import dual_softmax
from dense import DEVICE, encode, load_encoder
from gcn_items import aggregate, neighbour_mean
from rerank import load_reranker, rerank
from rerank_rev import query_side, score as score_rev
from retrieve import zscore
from text import item_text, review_texts
from v3_features import reviews_query, reviews_query_trunc

A, B, HUB = 0.5, 0.25, 1.0
N_CAND, DEPTH, CHUNK = 100, 50, 2000


def recall10(idx, sc, gold):
    top = np.take_along_axis(idx, np.argsort(-sc, 1)[:, :10], 1)
    return (top == gold[:, None]).any(1).mean()


def review_bonus(x, has, tau=1.0):
    xm = np.where(has, x, np.nan)
    z = (x - np.nanmean(xm, 1, keepdims=True)) / (np.nanstd(xm, 1, keepdims=True) + 1e-6)
    return np.maximum(np.where(has, z, -np.inf) - tau, 0)


class Stage1:
    def __init__(self, catalog, encoder_path, train_sample):
        self.catalog = catalog
        self.enc = load_encoder(encoder_path, 384)
        texts = [item_text(c) for c in catalog]
        self.bm25_meta = BM25(1.5, 1.0).fit(texts)
        meta = encode(self.enc, texts, max_seq_length=384)
        self.meta = F.normalize(torch.from_numpy(meta), dim=1).numpy()
        self.nbr, _ = neighbour_mean(self.meta, [c.get("store") or "" for c in catalog])
        self.q_sample = encode(self.enc, [reviews_query_trunc(x) for x in train_sample], max_seq_length=384)

    def set_known(self, known):
        """known: {item_idx: (bm25 text, dense text)} of reviews linked to products."""
        n = len(self.catalog)
        self.has = np.zeros(n, bool)
        self.has[list(known)] = True
        texts = [""] * n
        for i, (t, _) in known.items():
            texts[i] = t
        self.bm25_rev = BM25(1.5, 1.0).fit(texts)
        idx = np.array(sorted(known))
        e = encode(self.enc, [known[i][1] for i in idx], max_seq_length=384)
        rev = np.zeros_like(self.meta)
        rev[idx] = F.normalize(torch.from_numpy(e), dim=1).numpy()
        self.h = torch.from_numpy(aggregate(self.meta, rev, self.has, self.nbr, A, B)).to(DEVICE)
        self.mu = (torch.from_numpy(self.q_sample).to(DEVICE) @ self.h.T).mean(0)

    def features(self, bm25_q, dense_q):
        q_emb = encode(self.enc, dense_q, max_seq_length=384)
        cands, feats = [], []
        for s in range(0, len(bm25_q), CHUNK):
            q = torch.from_numpy(q_emb[s:s + CHUNK]).to(DEVICE)
            dg = (q @ self.h.T - HUB * self.mu[None, :]).float().cpu().numpy()
            bm = self.bm25_meta.score(bm25_q[s:s + CHUNK], binary=False)
            br = self.bm25_rev.score(bm25_q[s:s + CHUNK], binary=False)
            idx = topk_indices(0.25 * zscore(bm) + zscore(dg), N_CAND)
            cands.append(idx)
            feats.append(np.stack([np.take_along_axis(m, idx, 1) for m in (bm, br, dg)], -1))
        return np.concatenate(cands), np.concatenate(feats).astype(np.float32)


def stage1_score(feat, has, wb, bb):
    return wb * zscore(feat[:, :, 0]) + zscore(feat[:, :, 2]) + bb * review_bonus(feat[:, :, 1], has)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", default=str(ROOT / "models" / "biencoder_val_st"))
    args = parser.parse_args()

    set_seed()
    catalog, train, test = load_data()
    tr, va = split_train_val(train)
    ids = [c["item_id"] for c in catalog]
    id2idx = {x: i for i, x in enumerate(ids)}
    gold = np.array([id2idx[x["item_id"]] for x in va])
    rng = np.random.default_rng(SEED)
    st = Stage1(catalog, args.encoder, [tr[i] for i in rng.choice(len(tr), 3000, replace=False)])

    def kn(insts):
        return {id2idx[x["item_id"]]: (reviews_query(x), reviews_query_trunc(x)) for x in insts}

    known_a = kn(tr)
    known_b = dict(known_a)
    for x in va:
        known_b[id2idx[x["item_id"]]] = (reviews_query(x, [3, 4]), reviews_query_trunc(x, [3, 4]))
    splits = {"valA": (known_a, va, None), "valB": (known_b, va, [0, 1, 2]), "test": (kn(train), test, None)}

    data = {}
    for s, (known, insts, sub) in splits.items():
        pc, pf = OUTPUT_DIR / f"v4_{s}_cand.npy", OUTPUT_DIR / f"v4_{s}_feat.npy"
        if pc.exists():
            data[s] = (np.load(pc), np.load(pf))
        else:
            st.set_known(known)
            data[s] = st.features([reviews_query(x, sub) for x in insts], [reviews_query_trunc(x, sub) for x in insts])
            np.save(pc, data[s][0])
            np.save(pf, data[s][1])
        if s != "test":
            print(f"[VAL] {s} candidate Recall@100 = {(data[s][0] == gold[:, None]).any(1).mean():.4f}", flush=True)
    has = {s: np.isin(data[s][0], list(splits[s][0])) for s in splits}

    best = (None, -1)
    for wb, bb in itertools.product([0, 0.1, 0.25, 0.5], [0, 0.25, 0.5, 1.0]):
        r = [recall10(data[s][0], stage1_score(data[s][1], has[s], wb, bb), gold) for s in ("valA", "valB")]
        if np.mean(r) > best[1]:
            best = ((wb, bb), np.mean(r), *r)
    wb, bb = best[0]
    print(f"[VAL] stage-1 wb={wb} bonus={bb}: valA={best[2]:.4f} valB={best[3]:.4f} mean={best[1]:.4f}", flush=True)

    # ---- stage 2: two re-rankers on the top-DEPTH stage-1 candidates
    m_meta = load_reranker(ROOT / "models" / "reranker_listwise_L12")
    m_rev = load_reranker(ROOT / "models" / "reranker_rev2_L12")
    res = {}
    for s, (known, insts, sub) in splits.items():
        idx, feat = data[s]
        s1 = stage1_score(feat, has[s], wb, bb)
        order = np.argsort(-s1, 1)[:, :DEPTH]
        idx, s1 = np.take_along_axis(idx, order, 1), np.take_along_axis(s1, order, 1)
        q_insts = insts if sub is None else [dict(x, reviews=[x["reviews"][i] for i in sub]) for x in insts]
        known_rev = {id2idx[x["item_id"]]: review_texts(x) for x in (train if s == "test" else tr)}
        if s == "valB":
            for x in va:
                known_rev[id2idx[x["item_id"]]] = review_texts(x)[3:]
        p1, p2 = OUTPUT_DIR / f"v4_ce_meta_{s}.npy", OUTPUT_DIR / f"v4_ce_rev_{s}.npy"
        ce1 = np.load(p1) if p1.exists() else rerank(m_meta, q_insts, idx, catalog, depth=DEPTH)
        np.save(p1, ce1)
        ce2 = np.load(p2) if p2.exists() else score_rev(
            m_rev, [query_side(review_texts(x)) for x in q_insts], idx, catalog, known_rev)
        np.save(p2, ce2)
        res[s] = (idx, s1, ce1, ce2)
        if s != "test":
            print(f"[VAL] {s}: stage-1 {recall10(idx, s1, gold):.4f} | CE-meta {recall10(idx, ce1, gold):.4f} "
                  f"| CE-rev {recall10(idx, ce2, gold):.4f}", flush=True)

    best = (None, -1)
    for lam, c1, c2 in itertools.product([0.25, 0.5, 0.75, 1.0, 1.5], [0, 0.25, 0.5, 1.0], [0, 0.25, 0.5, 1.0]):
        if c1 == 0 and c2 == 0:
            continue
        r = [recall10(res[s][0], lam * zscore(res[s][1]) + c1 * zscore(res[s][2]) + c2 * zscore(res[s][3]), gold)
             for s in ("valA", "valB")]
        if np.mean(r) > best[1]:
            best = ((lam, c1, c2), np.mean(r), *r)
    lam, c1, c2 = best[0]
    print(f"[VAL] final lam={lam} c_meta={c1} c_rev={c2}: valA={best[2]:.4f} valB={best[3]:.4f} "
          f"mean={best[1]:.4f}", flush=True)

    idx, s1, ce1, ce2 = res["test"]
    sc = dual_softmax(idx, lam * zscore(s1) + c1 * zscore(ce1) + c2 * zscore(ce2), 1.0, 2.0)
    top = np.take_along_axis(idx, np.argsort(-sc, 1)[:, :10], 1)
    print("Saved", write_submission([x["query_id"] for x in test], [[ids[j] for j in r] for r in top],
                                    name="v4_dual"))


if __name__ == "__main__":
    main()
