"""Stage 1: tune hybrid weight on val, cache top-N candidates + hybrid scores for train/val/test,
and write the dense-only and hybrid submissions.

Outputs: outputs/cand_{split}.npy (item indices), outputs/cand_{split}_scores.npy (hybrid scores)
"""
import argparse

import numpy as np

from common import OUTPUT_DIR, ROOT, TOP_K, load_data, recall_at_k, set_seed, split_train_val, write_submission
from retrieve import HybridRetriever, tune_weight

N_CAND = 100


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", default=str(ROOT / "models" / "biencoder_val"))
    parser.add_argument("--tag", default="", help="suffix for submission names")
    parser.add_argument("--skip-train", action="store_true", help="do not recompute train candidates")
    args = parser.parse_args()

    set_seed()
    OUTPUT_DIR.mkdir(exist_ok=True)
    catalog, train, test = load_data()
    tr, va = split_train_val(train)
    item_ids = [c["item_id"] for c in catalog]
    to_ids = lambda idx: [[item_ids[j] for j in row] for row in idx]

    retriever = HybridRetriever(catalog, args.encoder)
    w, _ = tune_weight(retriever, va)
    print(f"Selected BM25 weight w={w}")

    splits = [("val", va), ("test", test)] + ([] if args.skip_train else [("train", tr)])
    for name, inst in splits:
        idx, sc = retriever.candidates(inst, w, n=N_CAND)
        np.save(OUTPUT_DIR / f"cand_{name}.npy", idx)
        np.save(OUTPUT_DIR / f"cand_{name}_scores.npy", sc)
        if name == "val":
            gold = [x["item_id"] for x in va]
            for k in (10, 50, 100):
                print(f"[VAL] stage-1 hybrid Recall@{k} = {recall_at_k(to_ids(idx), gold, k=k):.4f}")
        if name == "test":
            write_submission([x["query_id"] for x in test], to_ids(idx[:, :TOP_K]), name=f"hybrid{args.tag}")


if __name__ == "__main__":
    main()
