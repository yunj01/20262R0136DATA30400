"""Zero-shot dense retrieval with pretrained Contriever (no fine-tuning): val Recall@10 + submission."""
from common import TOP_K, load_data, recall_at_k, set_seed, split_train_val, write_submission
from dense import dense_topk, encode, load_encoder
from text import item_text, query_text

MODEL = "facebook/contriever-msmarco"


def main():
    set_seed()
    catalog, train, test = load_data()
    _, va = split_train_val(train)
    item_ids = [c["item_id"] for c in catalog]
    model = load_encoder(MODEL)
    d_emb = encode(model, [item_text(c) for c in catalog], max_seq_length=256)

    q_val = encode(model, [query_text(x) for x in va], max_seq_length=512)
    top = dense_topk(q_val, d_emb, TOP_K)
    print(f"[VAL] Contriever zero-shot Recall@10 = "
          f"{recall_at_k([[item_ids[j] for j in r] for r in top], [x['item_id'] for x in va]):.4f}")

    q_test = encode(model, [query_text(x) for x in test], max_seq_length=512)
    top = dense_topk(q_test, d_emb, TOP_K)
    print("Saved", write_submission([x["query_id"] for x in test], [[item_ids[j] for j in r] for r in top],
                                    name="dense_zeroshot"))


if __name__ == "__main__":
    main()
