"""Stage 1 with review expansion: products that appear in train_gold.json are also represented by
their known training reviews (the original platform linked reviews to products).

Per (query, item) features over the whole catalog:
  bm25_meta : BM25(query reviews, item metadata)
  bm25_rev  : BM25(query reviews, known reviews of the item)          (0 if none)
  dense_meta: bi-encoder  q . item_metadata
  dense_rev : bi-encoder  q . q'  where q' = encoded known reviews of the item (review-review similarity)

Validation splits (both use the train-split reviews as known reviews):
  valA: held-out instances as-is (their product has no known reviews)  -> unseen-product case
  valB: held-out instances, reviews[:3] = query, reviews[3:] = known reviews of the gold product
        -> product-seen-in-train case
Outputs outputs/v3_{split}_cand.npy [n, N] and outputs/v3_{split}_feat.npy [n, N, 4]
(candidates = top-60 by metadata features + next items by review features, 100 in total).
"""
import argparse

import numpy as np
import torch

from bm25 import BM25, topk_indices
from common import OUTPUT_DIR, ROOT, load_data, set_seed, split_train_val
from dense import DEVICE, encode, load_encoder
from retrieve import DENSE_QUERY_MAX_WORDS, zscore
from text import item_text, query_text, review_texts

N_CAND = 100
N_META = 60          # candidates reserved for the metadata-based ranking


def merge_topk(primary, secondary, n):
    """Row-wise union keeping primary order first, then unseen secondary items, truncated to n."""
    out = np.empty((len(primary), n), dtype=primary.dtype)
    for r in range(len(primary)):
        seen = dict.fromkeys(primary[r].tolist())
        for j in secondary[r].tolist():
            if len(seen) >= n:
                break
            seen.setdefault(j)
        out[r] = list(seen)[:n]
    return out
CHUNK = 2000
FEATURES = ["bm25_meta", "bm25_rev", "dense_meta", "dense_rev"]


def reviews_query(x, idx=None):
    texts = review_texts(x) if idx is None else [review_texts(x)[i] for i in idx]
    return " ".join(texts)


def reviews_query_trunc(x, idx=None, max_words=DENSE_QUERY_MAX_WORDS):
    texts = review_texts(x) if idx is None else [review_texts(x)[i] for i in idx]
    return " ".join(" ".join(t.split()[:max_words]) for t in texts)


class FeatureBuilder:
    def __init__(self, catalog, encoder_path, qq_encoder_path=None):
        self.catalog = catalog
        self.item_ids = [c["item_id"] for c in catalog]
        self.id2idx = {x: i for i, x in enumerate(self.item_ids)}
        meta = [item_text(c) for c in catalog]
        self.bm25_meta = BM25(1.5, 1.0).fit(meta)
        self.enc = load_encoder(encoder_path, 384)
        self.meta_emb = torch.from_numpy(encode(self.enc, meta, max_seq_length=384)).to(DEVICE)
        # optional dedicated review-review encoder for the dense_rev feature
        self.qq = load_encoder(qq_encoder_path, 256) if qq_encoder_path else self.enc

    def set_known_reviews(self, known):
        """known: {item_idx: (bm25 text, dense text)} of reviews linked to catalog items."""
        n = len(self.catalog)
        self.has_rev = np.zeros(n, bool)
        self.has_rev[list(known)] = True
        texts = ["" for _ in range(n)]
        for i, (t, _) in known.items():
            texts[i] = t
        self.bm25_rev = BM25(1.5, 1.0).fit(texts)
        rev_idx = np.array(sorted(known))
        emb = encode(self.qq, [known[i][1] for i in rev_idx], max_seq_length=384)
        full = np.zeros((n, emb.shape[1]), np.float32)
        full[rev_idx] = emb
        self.rev_emb = torch.from_numpy(full).to(DEVICE)

    def features(self, bm25_queries, dense_queries):
        q_emb = encode(self.enc, dense_queries, max_seq_length=384)
        q_rev = q_emb if self.qq is self.enc else encode(self.qq, dense_queries, max_seq_length=384)
        cands, feats = [], []
        for s in range(0, len(bm25_queries), CHUNK):
            q = torch.from_numpy(q_emb[s:s + CHUNK]).to(DEVICE)
            qr = torch.from_numpy(q_rev[s:s + CHUNK]).to(DEVICE)
            f = np.stack([
                self.bm25_meta.score(bm25_queries[s:s + CHUNK], binary=False),
                self.bm25_rev.score(bm25_queries[s:s + CHUNK], binary=False),
                (q @ self.meta_emb.T).float().cpu().numpy(),
                (qr @ self.rev_emb.T).float().cpu().numpy(),
            ], axis=-1)                                           # [c, n_items, 4]
            # items without known reviews: review features set to the per-query minimum
            for k in (1, 3):
                fk = f[:, :, k]
                fk[:, ~self.has_rev] = fk[:, self.has_rev].min(1, keepdims=True)
            # candidates: union of the top items by metadata features and by review features,
            # so products without known reviews are not crowded out by reviewed products
            z_meta = zscore(f[:, :, 0]) + zscore(f[:, :, 2])
            z_rev = zscore(f[:, :, 1]) + zscore(f[:, :, 3])
            idx = merge_topk(topk_indices(z_meta, N_META), topk_indices(z_rev, N_CAND), N_CAND)
            cands.append(idx)
            feats.append(np.take_along_axis(f, idx[:, :, None], axis=1))
        return np.concatenate(cands), np.concatenate(feats).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", default=str(ROOT / "models" / "biencoder_val_st"))
    parser.add_argument("--splits", default="valA,valB,test")
    parser.add_argument("--qq-encoder", default=None, help="review-review encoder for dense_rev")
    parser.add_argument("--tag", default="", help="suffix for output files")
    args = parser.parse_args()

    set_seed()
    catalog, train, test = load_data()
    tr, va = split_train_val(train)
    fb = FeatureBuilder(catalog, args.encoder, args.qq_encoder)
    known_of = lambda insts: {fb.id2idx[x["item_id"]]: (reviews_query(x), reviews_query_trunc(x)) for x in insts}

    for split in args.splits.split(","):
        if split == "valA":
            fb.set_known_reviews(known_of(tr))
            bq = [reviews_query(x) for x in va]; dq = [reviews_query_trunc(x) for x in va]
        elif split == "valB":
            known = known_of(tr)
            for x in va:
                known[fb.id2idx[x["item_id"]]] = (reviews_query(x, [3, 4]), reviews_query_trunc(x, [3, 4]))
            fb.set_known_reviews(known)
            bq = [reviews_query(x, [0, 1, 2]) for x in va]; dq = [reviews_query_trunc(x, [0, 1, 2]) for x in va]
        elif split == "test":
            fb.set_known_reviews(known_of(train))
            bq = [reviews_query(x) for x in test]; dq = [reviews_query_trunc(x) for x in test]
        cand, feat = fb.features(bq, dq)
        np.save(OUTPUT_DIR / f"v3{args.tag}_{split}_cand.npy", cand)
        np.save(OUTPUT_DIR / f"v3{args.tag}_{split}_feat.npy", feat)
        if split != "test":
            gold = np.array([fb.id2idx[x["item_id"]] for x in va])
            for k in (10, 50, 100):
                print(f"[{split}] candidate Recall@{k} = {(cand[:, :k] == gold[:, None]).any(1).mean():.4f}")


if __name__ == "__main__":
    main()
