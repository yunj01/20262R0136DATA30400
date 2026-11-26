"""Train a review-review encoder: reviews of the same product should be close.

Positive pairs come from splitting each training instance's five reviews into two disjoint groups
(random split per epoch copy), negatives are in-batch (other products). Used for the dense_rev feature:
similarity between a query's reviews and the known training reviews of a catalog product.
"""
import argparse
import random

from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments, losses)

from common import OUTPUT_DIR, ROOT, SEED, load_data, set_seed, split_train_val
from text import review_texts

MAX_WORDS = 60


def group_text(texts):
    return " ".join(" ".join(t.split()[:MAX_WORDS]) for t in texts)


def make_pairs(instances, copies=2, seed=SEED):
    rng = random.Random(seed)
    a, b = [], []
    for _ in range(copies):
        for x in instances:
            r = review_texts(x)
            perm = list(range(len(r)))
            rng.shuffle(perm)
            k = rng.choice([2, 3])
            a.append(group_text([r[i] for i in perm[:k]]))
            b.append(group_text([r[i] for i in perm[k:]]))
    return Dataset.from_dict({"anchor": a, "positive": b})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=str(ROOT / "models" / "biencoder_val_st"))
    parser.add_argument("--full", action="store_true", help="use all of train_gold (for test-time features)")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    set_seed()
    _, train, _ = load_data()
    instances = train if args.full else split_train_val(train)[0]
    ds = make_pairs(instances)
    model = SentenceTransformer(args.base)
    model.max_seq_length = 256
    loss = losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=32)
    out = ROOT / "models" / ("qq_full" if args.full else "qq_val")
    targs = SentenceTransformerTrainingArguments(
        output_dir=str(OUTPUT_DIR / "qq_ckpt"), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, learning_rate=2e-5, warmup_ratio=0.1,
        fp16=True, batch_sampler="no_duplicates", save_strategy="no", logging_steps=50,
        seed=SEED, report_to="none")
    SentenceTransformerTrainer(model=model, args=targs, train_dataset=ds, loss=loss).train()
    model.save(str(out))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
