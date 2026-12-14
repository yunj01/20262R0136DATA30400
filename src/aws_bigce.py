"""Large cross-encoder (DeBERTa-v3-large) trained and applied on the AWS SageMaker L4 notebook.

Training data = the 18,000 training instances + round-3 test pseudo-labels (pseudo_v8.json), exactly as the
MiniLM re-rankers of v7_train.py (validation products are never used, so validation stays clean and the
scores can be added as LambdaRank features). The model is a generic pre-trained encoder (no Amazon data).
  --model meta : query text vs. product metadata
  --model rev  : review-aware (rev2 recipe: 3-review queries, 2 known reviews on the product side)
Scores the top-50 re-ranking pools of both self-training rounds (v7, v8) on valA / valB / valA3 / test:
  outputs/big_{model}_{pool}_{split}.npy   [n, 50]
Each stage is skipped when its output already exists, so the script can be re-run after an interruption.
"""
import argparse
import json
import time

import numpy as np
import torch
from datasets import concatenate_datasets

from common import OUTPUT_DIR, ROOT, load_data, set_seed, split_train_val
from rerank import QUERY_MAX_WORDS, build_listwise_dataset, train_reranker
from rerank_rev import build_dataset as build_rev_dataset, cap_reviews, item_side, query_side
from sentence_transformers.cross_encoder import CrossEncoder
from text import item_text, query_text, review_texts


CHUNK = 100_000


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["meta", "rev"])
    parser.add_argument("--base", default="microsoft/deberta-v3-large")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch-lists", type=int, default=1)   # 2 lists x 8 docs x 512 tokens > 24 GB
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--pools", default="v7,v8")
    parser.add_argument("--score-batch", type=int, default=64)
    parser.add_argument("--max-train", type=int, default=0, help="debug: use only this many training lists")
    parser.add_argument("--max-rows", type=int, default=0, help="debug: score only this many queries per split")
    parser.add_argument("--splits", default="valA,valB,valA3,test", help="splits to score")
    parser.add_argument("--chunks", default="", help="only score these chunk indices, e.g. 6-10 (to split a run across machines)")
    parser.add_argument("--pseudo", default="pseudo_v8", help="test pseudo-label file stem in outputs/")
    parser.add_argument("--tag", default="", help="suffix of the model dir and score files, e.g. _base")
    args = parser.parse_args()
    set_seed()
    catalog, train, test = load_data()
    tr, va = split_train_val(train)
    id2idx = {c["item_id"]: i for i, c in enumerate(catalog)}
    out = ROOT / "models" / f"bigce_{args.model}{args.tag}"
    name = f"{args.model}{args.tag}"
    lo, hi = map(int, args.chunks.split("-")) if args.chunks else (0, 0)

    if not (out / "config.json").exists():
        pseudo = {p["query_id"]: p["item_id"] for p in json.load(open(OUTPUT_DIR / f"{args.pseudo}.json", encoding="utf-8"))}
        extra = [dict(x, item_id=pseudo[x["query_id"]]) for x in test if x["query_id"] in pseudo]
        extra_cand = np.load(OUTPUT_DIR / f"{args.pseudo}_cand.npy")
        cand = np.load(OUTPUT_DIR / "cand_train.npy")
        if args.model == "meta":
            ds = concatenate_datasets([build_listwise_dataset(tr, cand, catalog),
                                       build_listwise_dataset(extra, extra_cand, catalog, seed=1)])
        else:
            known = {id2idx[x["item_id"]]: review_texts(x) for x in tr}
            ds = concatenate_datasets([build_rev_dataset(tr, cand, catalog, known),
                                       build_rev_dataset(extra, extra_cand, catalog, known, seed=1)])
        ds = ds.shuffle(seed=42)
        if args.max_train:
            ds = ds.select(range(args.max_train))
        log(f"training {args.base} ({args.model}) on {len(ds)} lists, {args.epochs} epochs")
        train_reranker(ds, out, loss_name="listwise", epochs=args.epochs, base=args.base, lr=args.lr,
                       batch_lists=args.batch_lists, grad_accum=args.grad_accum, bf16=True,
                       max_length=args.max_length, mini_batch=16)
        log(f"saved {out}")

    model = CrossEncoder(str(out), max_length=args.max_length)
    model.model.to(torch.bfloat16)
    item_texts = [item_text(c) for c in catalog]
    revA = {id2idx[x["item_id"]]: review_texts(x) for x in tr}
    revB = dict(revA)
    for x in va:
        revB[id2idx[x["item_id"]]] = review_texts(x)[3:]
    revT = {id2idx[x["item_id"]]: review_texts(x) for x in train}
    splits = {"valA": (revA, va, None), "valB": (revB, va, [0, 1, 2]), "valA3": (revA, va, [0, 1, 2]),
              "test": (revT, test, None)}
    pools = args.pools.split(",")
    for s, (rev, insts, sub) in splits.items():
        if s not in args.splits.split(","):
            continue
        paths = {p: OUTPUT_DIR / f"big_{name}_{p}_{s}.npy" for p in pools}
        if all(x.exists() for x in paths.values()):
            continue
        idx = {p: np.take_along_axis(np.load(OUTPUT_DIR / f"{p}_{s}_cand.npy"),
                                     np.load(OUTPUT_DIR / f"{p}_{s}_top.npy"), 1) for p in pools}
        q = insts if sub is None else [dict(x, reviews=[x["reviews"][i] for i in sub]) for x in insts]
        if args.model == "meta":
            qt = [query_text(x, QUERY_MAX_WORDS) for x in q]
            make = lambda i, j: (qt[i], item_texts[j])
        else:
            qs = [query_side(review_texts(x)) for x in q]
            make = lambda i, j: (qs[i], item_side(catalog[j], cap_reviews(rev.get(j))))
        if args.max_rows:
            idx = {p: v[:args.max_rows] for p, v in idx.items()}
        keys = sorted({(i, j) for p in pools for i, row in enumerate(idx[p].tolist()) for j in row})
        log(f"{s}: scoring {len(keys)} pairs")
        sc = []
        for c, start in enumerate(range(0, len(keys), CHUNK)):  # chunk files make long runs resumable
            part = OUTPUT_DIR / f"big_{name}_{s}_part{c}.npy"
            if part.exists():
                sc.append(np.load(part))
                continue
            if args.chunks and not (lo <= c <= hi):
                continue
            sc.append(model.predict([make(i, j) for i, j in keys[start:start + CHUNK]], batch_size=args.score_batch,
                                    show_progress_bar=False, convert_to_numpy=True).astype(np.float32))
            np.save(part, sc[-1])
            log(f"{s}: {min(start + CHUNK, len(keys))}/{len(keys)}")
        if sum(map(len, sc)) != len(keys):
            log(f"{s}: chunks {args.chunks} done, other parts missing -> not saved")
            continue
        d = dict(zip(keys, map(float, np.concatenate(sc))))
        for p in pools:
            np.save(paths[p], np.array([[d[(i, j)] for j in row] for i, row in enumerate(idx[p].tolist())],
                                       np.float32))
        log(f"{s}: saved")
    log("done")


if __name__ == "__main__":
    main()
