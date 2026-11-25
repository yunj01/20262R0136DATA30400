"""Compute category-match features for cached candidates (lectures 12-15: leveraging relations).

Outputs:
  outputs/cat_item_dist.npy          [n_items, C] propagated item category distributions
  outputs/cat_query_{split}.npy      [n, C] predicted query (review) category distributions
  outputs/cat_match_{split}.npy      [n, N_CAND] p_query . p_item for each cached candidate
"""
import argparse

import numpy as np

from category import (knn_graph, label_propagation, load_taxonomy, predict_proba, store_graph,
                      train_query_classifier)
from common import DATA_DIR, OUTPUT_DIR, ROOT, load_data, set_seed, split_train_val
from dense import encode, load_encoder
from retrieve import DENSE_QUERY_MAX_WORDS
from text import item_text, query_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", default=str(ROOT / "models" / "biencoder_val"))
    parser.add_argument("--knn", type=int, default=10)
    args = parser.parse_args()

    set_seed()
    catalog, train, test = load_data()
    tr, va = split_train_val(train)
    cat2id = load_taxonomy(DATA_DIR / "category_taxonomy.txt")
    n_cls = len(cat2id)
    id2idx = {c["item_id"]: i for i, c in enumerate(catalog)}

    enc = load_encoder(args.encoder, 384)
    item_emb = encode(enc, [item_text(c) for c in catalog], max_seq_length=384)
    q = {name: encode(enc, [query_text(x, DENSE_QUERY_MAX_WORDS) for x in inst], max_seq_length=384)
         for name, inst in [("train", tr), ("val", va), ("test", test)]}

    # --- item side: label propagation over k-NN + same-store graph; only train-split gold items labeled
    labels = -np.ones(len(catalog), dtype=np.int64)
    for x in tr:
        labels[id2idx[x["item_id"]]] = cat2id[x["category_path"]]
    adj = knn_graph(item_emb, k=args.knn) + store_graph([c.get("store") or "" for c in catalog])
    adj.data[:] = 1.0
    item_dist = label_propagation(adj, labels, n_cls)
    np.save(OUTPUT_DIR / "cat_item_dist.npy", item_dist)
    va_items = [id2idx[x["item_id"]] for x in va]
    va_cats = np.array([cat2id[x["category_path"]] for x in va])
    print(f"[VAL] propagated item category accuracy (held-out val gold items) = "
          f"{(item_dist[va_items].argmax(1) == va_cats).mean():.4f}")

    # --- query side: linear classifier on review embeddings
    clf = train_query_classifier(q["train"], [cat2id[x["category_path"]] for x in tr], n_cls)
    for name in ["val", "test"]:
        p = predict_proba(clf, q[name])
        np.save(OUTPUT_DIR / f"cat_query_{name}.npy", p)
        if name == "val":
            print(f"[VAL] review category classifier accuracy = {(p.argmax(1) == va_cats).mean():.4f}")
        cand = np.load(OUTPUT_DIR / f"cand_{name}.npy")
        match = np.concatenate([np.einsum("nc,nkc->nk", p[s:s + 1000], item_dist[cand[s:s + 1000]])
                                for s in range(0, len(cand), 1000)])
        np.save(OUTPUT_DIR / f"cat_match_{name}.npy", match.astype(np.float32))


if __name__ == "__main__":
    main()
