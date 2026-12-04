"""Stage 2: cross-encoder re-ranker fine-tuned with a learning-to-rank (LambdaLoss) objective."""
import random

import numpy as np
import torch
from datasets import Dataset
from sentence_transformers.cross_encoder import (CrossEncoder, CrossEncoderTrainer,
                                                 CrossEncoderTrainingArguments, losses)

from common import OUTPUT_DIR, SEED
from text import item_text, query_text

BASE_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_LENGTH = 512
QUERY_MAX_WORDS = 40   # per-review word cap: keeps all five reviews and leaves room for the item text


def build_listwise_dataset(instances, cand_idx, catalog, n_neg=7, pool=30, seed=SEED, max_words=QUERY_MAX_WORDS):
    """One list per instance: gold item + n_neg negatives sampled from the stage-1 top-`pool`."""
    rng = random.Random(seed)
    id2idx = {c["item_id"]: i for i, c in enumerate(catalog)}
    queries, docs, labels = [], [], []
    for x, row in zip(instances, cand_idx):
        gold = id2idx[x["item_id"]]
        negs = [j for j in row[:pool] if j != gold]
        chosen = [gold] + rng.sample(negs, min(n_neg, len(negs)))
        rng.shuffle(chosen)
        queries.append(query_text(x, max_words))
        docs.append([item_text(catalog[j]) for j in chosen])
        labels.append([1.0 if j == gold else 0.0 for j in chosen])
    return Dataset.from_dict({"query": queries, "docs": docs, "labels": labels})


def to_pointwise(dataset):
    """Flatten (query, docs, labels) lists into (query, doc, label) pairs for point-wise BCE."""
    q, d, y = [], [], []
    for ex in dataset:
        for doc, lab in zip(ex["docs"], ex["labels"]):
            q.append(ex["query"]); d.append(doc); y.append(lab)
    return Dataset.from_dict({"query": q, "doc": d, "label": y}).shuffle(seed=SEED)


def train_reranker(dataset, out_dir, loss_name="listwise", epochs=1, base=BASE_RERANKER, batch_lists=8, grad_accum=1,
                   lr=2e-5, bf16=False, max_length=MAX_LENGTH, mini_batch=32, grad_ckpt=False):
    """Learning-to-rank objectives (lecture 10):
    pointwise: binary cross-entropy per (query, doc) pair
    pairwise : RankNet, relevant doc scored above each irrelevant doc
    listwise : ListNet, softmax cross-entropy over the whole candidate list
    """
    model = CrossEncoder(base, num_labels=1, max_length=max_length)
    if grad_ckpt:
        model.model.gradient_checkpointing_enable()
    batch_size = batch_lists                # lists per step
    if loss_name == "pointwise":
        dataset = to_pointwise(dataset)
        loss = losses.BinaryCrossEntropyLoss(model)
        batch_size = batch_lists * 8        # pairs per step (same number of docs as 8-doc lists)
    elif loss_name == "pairwise":
        loss = losses.RankNetLoss(model, mini_batch_size=mini_batch)
    elif loss_name == "listwise":
        loss = losses.ListNetLoss(model, mini_batch_size=mini_batch)
    else:
        raise ValueError(loss_name)
    args = CrossEncoderTrainingArguments(
        output_dir=str(OUTPUT_DIR / "reranker_ckpt"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        warmup_ratio=0.1,
        fp16=not bf16,
        bf16=bf16,
        save_strategy="no",
        logging_steps=100,
        seed=SEED,
        report_to="none",
    )
    CrossEncoderTrainer(model=model, args=args, train_dataset=dataset, loss=loss).train()
    model.save(str(out_dir))
    return model


def load_reranker(path):
    model = CrossEncoder(str(path), max_length=MAX_LENGTH)
    if torch.cuda.is_available():
        model.model.half()
    return model


def rerank(model, instances, cand_idx, catalog, depth=50, batch_size=128, max_words=QUERY_MAX_WORDS):
    """Cross-encoder scores [n_instances, depth] for the top-`depth` stage-1 candidates."""
    item_texts = [item_text(c) for c in catalog]
    pairs = [(query_text(x, max_words), item_texts[j]) for x, row in zip(instances, cand_idx) for j in row[:depth]]
    scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True)
    return np.asarray(scores, dtype=np.float32).reshape(len(instances), depth)
