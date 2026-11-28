"""v8: per-review matching features on the v7 re-ranking pool (metadata side only, no known reviews).

The stage-1 and cross-encoder scores see the query as one concatenated (truncated) text. A single review that
names the brand or model is diluted there, so each review is also matched separately:
  dense_max / dense_mean : bi-encoder similarity of each review to the product metadata (max / mean)
  bm25_max  / bm25_mean  : BM25 of each review against the product metadata (max / mean)
  title_cov              : max over reviews of the IDF-weighted share of title tokens present in the review
  store_frac             : share of reviews that contain every token of the store (brand) name
Output: outputs/{prefix}_lex_{split}.npy  [n, DEPTH, 6]
"""
import argparse

import numpy as np
import torch

from bm25 import BM25
from common import OUTPUT_DIR, ROOT, load_data, set_seed, split_train_val
from dense import DEVICE, encode, load_encoder
from text import item_text, review_texts, tokenize

LEX_NAMES = ["dense_max", "dense_mean", "bm25_max", "bm25_mean", "title_cov", "store_frac"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="v7")
    parser.add_argument("--encoder", default="biencoder_val_st2")
    parser.add_argument("--splits", default="valA,valB,valA3,test")
    args = parser.parse_args()
    set_seed()
    catalog, train, test = load_data()
    _, va = split_train_val(train)
    texts = [item_text(c) for c in catalog]
    bm = BM25(k1=1.5, b=1.0).fit(texts)
    vocab = bm.vectorizer.vocabulary_
    idf = bm.idf
    title_tok = [[vocab[t] for t in set(tokenize(c.get("title") or "")) if t in vocab] for c in catalog]
    store_tok = [set(tokenize(c.get("store") or "")) for c in catalog]

    enc = load_encoder(ROOT / "models" / args.encoder)
    item_emb = torch.from_numpy(encode(enc, texts, max_seq_length=256)).to(DEVICE)

    splits = {"valA": (va, None), "valB": (va, [0, 1, 2]), "valA3": (va, [0, 1, 2]), "test": (test, None)}
    splits = {s: splits[s] for s in args.splits.split(",")}
    done = {}
    for s, (insts, sub) in splits.items():
        idx = np.take_along_axis(np.load(OUTPUT_DIR / f"{args.prefix}_{s}_cand.npy"),
                                 np.load(OUTPUT_DIR / f"{args.prefix}_{s}_top.npy"), 1)
        key = (id(insts), str(sub))
        revs = [[r for i, r in enumerate(review_texts(x)) if sub is None or i in sub] for x in insts]
        if key in done and np.array_equal(done[key][0], idx):
            np.save(OUTPUT_DIR / f"{args.prefix}_lex_{s}.npy", done[key][1])
            print(f"saved {args.prefix}_lex_{s}.npy (reused)", flush=True)
            continue
        flat = [r for rs in revs for r in rs]
        owner = np.repeat(np.arange(len(revs)), [len(rs) for rs in revs])
        q_emb = torch.from_numpy(encode(enc, flat, max_seq_length=256)).to(DEVICE)
        qm = bm.query_matrix(flat).tocsr()
        out = np.zeros(idx.shape + (len(LEX_NAMES),), np.float32)
        starts = np.r_[0, np.cumsum([len(rs) for rs in revs])]
        for i in range(len(revs)):
            a, b = starts[i], starts[i + 1]
            c = idx[i]
            d = (q_emb[a:b] @ item_emb[c].T).float().cpu().numpy()  # [n_rev, DEPTH]
            q = qm[a:b]
            bs = (q @ bm.doc_weights[c].T).toarray()
            qtok = [set(q[k].indices.tolist()) for k in range(b - a)]
            rtok = [set(tokenize(r)) for r in revs[i]]
            cov = np.zeros((b - a, len(c)), np.float32)
            st = np.zeros((b - a, len(c)), np.float32)
            for j, item in enumerate(c.tolist()):
                tt = title_tok[item]
                w = idf[tt].sum() if tt else 0.0
                for k in range(b - a):
                    if w > 0:
                        cov[k, j] = sum(idf[t] for t in tt if t in qtok[k]) / w
                    if store_tok[item]:
                        st[k, j] = float(store_tok[item] <= rtok[k])
            out[i, :, 0], out[i, :, 1] = d.max(0), d.mean(0)
            out[i, :, 2], out[i, :, 3] = bs.max(0), bs.mean(0)
            out[i, :, 4], out[i, :, 5] = cov.max(0), st.mean(0)
        assert (owner[starts[:-1]] == np.arange(len(revs))).all()
        done[key] = (idx, out)
        np.save(OUTPUT_DIR / f"{args.prefix}_lex_{s}.npy", out)
        print(f"saved {args.prefix}_lex_{s}.npy", flush=True)


if __name__ == "__main__":
    main()
