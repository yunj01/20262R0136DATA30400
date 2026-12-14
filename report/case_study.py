"""Select one success and one failure case on valA (final xlMIX LambdaRank, round 3) for the report.
Prints only product metadata and ranks; the review texts are looked up by hand (query id is printed)."""
import sys
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "src"))
from common import OUTPUT_DIR, load_data, split_train_val

catalog, train, test = load_data()
tr, va = split_train_val(train)
ids = [c["item_id"] for c in catalog]
id2idx = {x: i for i, x in enumerate(ids)}
gold = np.array([id2idx[x["item_id"]] for x in va])
known = {id2idx[x["item_id"]] for x in tr}
cand, top = np.load(OUTPUT_DIR / "v8_valA_cand.npy"), np.load(OUTPUT_DIR / "v8_valA_top.npy")
idx = np.take_along_axis(cand, top, 1)
sc = np.load(OUTPUT_DIR / "v8xlMIX_ltr_oof_valA.npy")
order = np.argsort(-sc, 1)
final_rank = np.full(len(va), 999)
pool_rank = np.full(len(va), 999)
for i in range(len(va)):
    w = np.where(idx[i] == gold[i])[0]
    if len(w):
        pool_rank[i] = w[0]
        final_rank[i] = np.where(order[i] == w[0])[0][0]
print("valA R@10", (final_rank < 10).mean(), "gold in pool", (pool_rank < 999).mean(),
      "gold has known reviews", np.mean([g in known for g in gold]))

def show(c):
    m = catalog[c]
    t = (m.get("title") or "")[:110]
    return f"[{ids[c]}] store={m.get('store')!r} cat={m.get('main_category')!r} known_reviews={c in known} | {t}"

def case(i, label):
    print(f"\n=== {label}: val position {i}, query/instance keys {[k for k in va[i] if k != 'reviews']}")
    print("ratings", [r.get("rating") for r in va[i]["reviews"]])
    print(f"gold stage-1 pool rank {pool_rank[i] + 1}, final rank {final_rank[i] + 1}")
    print("GOLD ", show(gold[i]))
    for r in range(3):
        print(f"top{r + 1}", show(idx[i][order[i][r]]), f"score={sc[i][order[i][r]]:.2f}")

succ = np.where((final_rank == 0) & (pool_rank >= 15) & (pool_rank < 999))[0]
fail = np.where((final_rank >= 10) & (final_rank < 999))[0]
print("candidates success", len(succ), "fail", len(fail))
# failure where top-1 shares the store with the gold (near-duplicate confusion)
same = [i for i in fail if catalog[idx[i][order[i][0]]].get("store") == catalog[gold[i]].get("store")]
print("fail with same-store top1", len(same), "of", len(fail))
for i in succ[:2]: case(i, "SUCCESS")
for i in same[:2]: case(i, "FAILURE same store")
