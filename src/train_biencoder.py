"""Fine-tune the Contriever bi-encoder on (5 reviews -> gold item) pairs.

Loss: CachedMultipleNegativesRankingLoss (in-batch negatives + one BM25 hard negative per query,
GradCache so a large batch fits in 8GB GPU memory).
"""
import argparse
import json
import random

import numpy as np
from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments, losses)

from bm25 import BM25, topk_indices
from common import OUTPUT_DIR, ROOT, SEED, load_data, set_seed, split_train_val
from text import item_text, query_text

BASE_MODEL = "facebook/contriever-msmarco"
MODEL_DIR = ROOT / "models" / "biencoder"
QUERY_MAX_WORDS = 60   # per-review word cap so all five reviews fit in 384 tokens


def bm25_hard_negatives(instances, catalog, n_pool=30, seed=SEED):
    """For each instance, sample one BM25 top-n_pool item that is not the gold item."""
    item_ids = [c["item_id"] for c in catalog]
    bm25 = BM25(1.5, 1.0).fit([item_text(c) for c in catalog])
    rng = random.Random(seed)
    negs = []
    for start in range(0, len(instances), 2000):
        batch = instances[start:start + 2000]
        top = topk_indices(bm25.score([query_text(x) for x in batch], binary=False), n_pool)
        for x, row in zip(batch, top):
            cands = [j for j in row if item_ids[j] != x["item_id"]]
            negs.append(rng.choice(cands))
    return negs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="train on all of train_gold (final model)")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--neg-source", default="bm25", choices=["bm25", "stage1"],
                        help="bm25: BM25 hard negatives; stage1: negatives mined from cached hybrid candidates")
    parser.add_argument("--base", default=BASE_MODEL)
    parser.add_argument("--tag", default="")
    parser.add_argument("--pseudo", default=None,
                        help="JSON list of {query_id, item_id} pseudo-labels for test instances (self-training)")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    set_seed()
    catalog, train, test = load_data()
    instances = train if args.full else split_train_val(train)[0]
    if args.pseudo:
        # Self-training (P2): add confidently matched test instances as extra (reviews, item) pairs
        pseudo = {p["query_id"]: p["item_id"] for p in json.load(open(args.pseudo, encoding="utf-8"))}
        extra = [dict(x, item_id=pseudo[x["query_id"]]) for x in test if x["query_id"] in pseudo]
        print(f"Adding {len(extra)} pseudo-labeled test instances")
        instances = instances + extra
    id2item = {c["item_id"]: c for c in catalog}
    if args.neg_source == "bm25":
        negs = bm25_hard_negatives(instances, catalog)
    else:
        assert not args.full, "stage1 candidates are cached for the train split only"
        cand = np.load(OUTPUT_DIR / "cand_train.npy")
        rng = random.Random(SEED)
        negs = [rng.choice([j for j in row[:30] if catalog[j]["item_id"] != x["item_id"]])
                for x, row in zip(instances, cand)]

    ds = Dataset.from_dict({
        "anchor": [query_text(x, QUERY_MAX_WORDS) for x in instances],
        "positive": [item_text(id2item[x["item_id"]]) for x in instances],
        "negative": [item_text(catalog[j]) for j in negs],
    })

    model = SentenceTransformer(args.base)
    model.max_seq_length = 384
    loss = losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=16)

    out_dir = MODEL_DIR.with_name(("biencoder" if args.full else "biencoder_val") + args.tag)
    targs = SentenceTransformerTrainingArguments(
        output_dir=str(OUTPUT_DIR / "biencoder_ckpt"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        fp16=True,
        batch_sampler="no_duplicates",
        save_strategy="no",
        logging_steps=50,
        seed=SEED,
        report_to="none",
    )
    trainer = SentenceTransformerTrainer(model=model, args=targs, train_dataset=ds, loss=loss)
    trainer.train()
    model.save(str(out_dir))
    print(f"Saved {out_dir}")


if __name__ == "__main__":
    main()
