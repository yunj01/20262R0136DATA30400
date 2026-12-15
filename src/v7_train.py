"""Self-training round 2: re-train the two cross-encoders on training instances + v6 pseudo-labels.

Training lists for pseudo-labelled test queries use the v6 re-ranking pool as hard negatives.
  --model meta : metadata re-ranker (listwise, MiniLM-L12)   -> models/reranker_listwise_L12_st2
  --model rev  : review-aware re-ranker (rev2 recipe)         -> models/reranker_rev2_L12_st2
"""
import argparse
import json

import numpy as np
from datasets import concatenate_datasets

from common import OUTPUT_DIR, ROOT, load_data, set_seed, split_train_val
from rerank import build_listwise_dataset, train_reranker
from rerank_rev import build_dataset as build_rev_dataset
from text import review_texts

L12 = "cross-encoder/ms-marco-MiniLM-L-12-v2"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["meta", "rev"])
    parser.add_argument("--pseudo", default=str(OUTPUT_DIR / "pseudo_v6.json"))
    parser.add_argument("--batch-lists", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--tag", default="_st2")
    parser.add_argument("--base", default=L12, help="e.g. cross-encoder/ms-marco-electra-base")
    parser.add_argument("--name", default=None, help="model name prefix (default: reranker_listwise_L12 / reranker_rev2_L12)")
    parser.add_argument("--bf16", action="store_true", help="bf16 instead of fp16 (DeBERTa-v3 overflows in fp16)")
    parser.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (larger backbones on 8 GB)")
    parser.add_argument("--mini-batch", type=int, default=32, help="pairs per forward pass in the cached list-wise loss")
    parser.add_argument("--full", action="store_true",
                        help="final model: also train on the 2,000 validation instances (negatives from the v8 pool)")
    args = parser.parse_args()
    set_seed()
    catalog, train, test = load_data()
    tr, va = split_train_val(train)
    id2idx = {c["item_id"]: i for i, c in enumerate(catalog)}
    pseudo = {p["query_id"]: p["item_id"] for p in json.load(open(args.pseudo, encoding="utf-8"))}
    extra = [dict(x, item_id=pseudo[x["query_id"]]) for x in test if x["query_id"] in pseudo]
    extra_cand = np.load(str(args.pseudo).replace(".json", "_cand.npy"))
    cand = np.load(OUTPUT_DIR / "cand_train.npy")
    if args.full:
        va_pool = np.take_along_axis(np.load(OUTPUT_DIR / "v8_valA_cand.npy"), np.load(OUTPUT_DIR / "v8_valA_top.npy"), 1)
        tr, cand = tr + va, np.concatenate([cand[:, :30], va_pool[:, :30]])
    print(f"{len(tr)} training + {len(extra)} pseudo-labelled instances", flush=True)

    if args.model == "meta":
        ds = concatenate_datasets([build_listwise_dataset(tr, cand, catalog),
                                   build_listwise_dataset(extra, extra_cand, catalog, seed=1)]).shuffle(seed=42)
        out = ROOT / "models" / f"{args.name or 'reranker_listwise_L12'}{args.tag}"
    else:
        known = {id2idx[x["item_id"]]: review_texts(x) for x in tr}
        ds = concatenate_datasets([build_rev_dataset(tr, cand, catalog, known),
                                   build_rev_dataset(extra, extra_cand, catalog, known, seed=1)]).shuffle(seed=42)
        out = ROOT / "models" / f"{args.name or 'reranker_rev2_L12'}{args.tag}"
    train_reranker(ds, out, loss_name="listwise", epochs=1, base=args.base, batch_lists=args.batch_lists,
                   grad_accum=args.grad_accum, bf16=args.bf16, grad_ckpt=args.grad_ckpt, mini_batch=args.mini_batch)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
