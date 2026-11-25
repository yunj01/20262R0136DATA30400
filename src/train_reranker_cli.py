"""Train a cross-encoder re-ranker from cached stage-1 candidates (outputs/cand_train.npy)."""
import argparse

import numpy as np

from common import OUTPUT_DIR, ROOT, load_data, set_seed, split_train_val
from rerank import build_listwise_dataset, train_reranker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loss", default="listwise", choices=["pointwise", "pairwise", "listwise"])
    parser.add_argument("--n-neg", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--tag", default="")
    parser.add_argument("--base", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--max-words", type=int, default=40)
    parser.add_argument("--batch-lists", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    args = parser.parse_args()

    set_seed()
    catalog, train, _ = load_data()
    tr, _ = split_train_val(train)
    cand = np.load(OUTPUT_DIR / "cand_train.npy")
    ds = build_listwise_dataset(tr, cand, catalog, n_neg=args.n_neg, max_words=args.max_words)
    out = ROOT / "models" / f"reranker_{args.loss}{args.tag}"
    train_reranker(ds, out, loss_name=args.loss, epochs=args.epochs, base=args.base, batch_lists=args.batch_lists, grad_accum=args.grad_accum)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
