"""Cross-encoder re-ranker that also reads the known training reviews of a product.

Item side input = metadata (truncated) + " Reviews: " + N_KNOWN known reviews of the product (if any).
Training simulates both test situations from train_gold instances:
  seen   (p=0.5): query = 3 random reviews, gold item side gets the other 2 reviews
  unseen (p=0.5): query = 3 random reviews, gold item side is metadata only
Negatives come from stage-1 candidates; a negative that is a training product carries its own reviews.
Loss: ListNet (list-wise learning to rank, lecture 10).
"""
import argparse
import random

import numpy as np
from datasets import Dataset

from common import OUTPUT_DIR, ROOT, SEED, load_data, set_seed, split_train_val
from rerank import train_reranker
from text import item_text, review_texts

META_WORDS = 100
REV_WORDS = 25      # per known review
Q_TOTAL_WORDS = 120 # query budget, split evenly over its reviews (3 reviews x 40 words, 5 x 24)
N_KNOWN = 2         # every product shows exactly this many known reviews (train, val and test alike),
                    # otherwise the review count leaks the label (gold had 2 reviews, negatives 5)


def cap_reviews(reviews, rng=None):
    """Keep N_KNOWN reviews: a random subset when rng is given (training), else the first ones."""
    if not reviews:
        return reviews
    if rng is None:
        return reviews[:N_KNOWN]
    return rng.sample(reviews, min(N_KNOWN, len(reviews)))


def cut(t, n):
    return " ".join(t.split()[:n])


def item_side(item, reviews=None):
    text = cut(item_text(item), META_WORDS)
    if reviews:
        text += " Reviews: " + " | ".join(cut(r, REV_WORDS) for r in reviews)
    return text


def query_side(reviews):
    per = Q_TOTAL_WORDS // len(reviews)
    return " ".join(cut(r, per) for r in reviews)


def build_dataset(instances, cand_idx, catalog, known, n_neg=7, pool=30, seed=SEED):
    """known: {item_idx: [review texts]} of products linked to other training instances."""
    rng = random.Random(seed)
    id2idx = {c["item_id"]: i for i, c in enumerate(catalog)}
    queries, docs, labels = [], [], []
    for x, row in zip(instances, cand_idx):
        gold = id2idx[x["item_id"]]
        revs = review_texts(x)
        perm = list(range(len(revs)))
        rng.shuffle(perm)
        # the query always uses 3 reviews, so its length does not reveal which situation it is
        q_revs = [revs[i] for i in perm[:3]]
        if rng.random() < 0.5:                       # seen-product simulation
            gold_revs = [revs[i] for i in perm[3:]]
        else:                                        # unseen product
            gold_revs = None
        negs = [j for j in row[:pool] if j != gold]
        chosen = [gold] + rng.sample(negs, min(n_neg, len(negs)))
        rng.shuffle(chosen)
        queries.append(query_side(q_revs))
        docs.append([item_side(catalog[j], cap_reviews(gold_revs if j == gold else known.get(j), rng))
                     for j in chosen])
        labels.append([1.0 if j == gold else 0.0 for j in chosen])
    return Dataset.from_dict({"query": queries, "docs": docs, "labels": labels})


def score(model, query_texts, cand_idx, catalog, known, batch_size=128):
    pairs = [(q, item_side(catalog[j], cap_reviews(known.get(j)))) for q, row in zip(query_texts, cand_idx) for j in row]
    s = model.predict(pairs, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True)
    return np.asarray(s, np.float32).reshape(cand_idx.shape)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="cross-encoder/ms-marco-MiniLM-L-12-v2")
    parser.add_argument("--batch-lists", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()

    set_seed()
    catalog, train, _ = load_data()
    tr, _ = split_train_val(train)
    id2idx = {c["item_id"]: i for i, c in enumerate(catalog)}
    # each training instance's product is known through the *other* training instances only;
    # since products are unique within train_gold, negatives' reviews come from their own instance.
    known = {id2idx[x["item_id"]]: review_texts(x) for x in tr}
    cand = np.load(OUTPUT_DIR / "cand_train.npy")
    ds = build_dataset(tr, cand, catalog, known)
    out = ROOT / "models" / "reranker_rev2_L12"
    train_reranker(ds, out, loss_name="listwise", epochs=args.epochs, base=args.base, batch_lists=args.batch_lists)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
