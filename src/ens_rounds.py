"""Ensemble of two self-training rounds: average of per-query z-scored LambdaRank scores over the union
of both re-ranking pools (v7 = round 2, v8 = round 3), then dual softmax. Usage: python ens_rounds.py [w [test prefix of round 3 [LTR tag of round 2 [LTR tag of round 3]]]]"""
import sys
import numpy as np
from common import OUTPUT_DIR, load_data, split_train_val, write_submission
from retrieve import zscore
from dedup import dual_softmax
from v4 import recall10
cat,train,test=load_data(); tr,va=split_train_val(train)
ids=[c["item_id"] for c in cat]; id2={x:i for i,x in enumerate(ids)}; gold=np.array([id2[x["item_id"]] for x in va])
def pool(p,s): return np.take_along_axis(np.load(OUTPUT_DIR/f"{p}_{s}_cand.npy"),np.load(OUTPUT_DIR/f"{p}_{s}_top.npy"),1)
def merge(s, w, oof=True):
    out_i, out_s = [], []
    A=(pool("v7",s), np.load(OUTPUT_DIR/(f"v7{TAG_A}_ltr_oof_{s}.npy" if oof else f"v7{TAG_A}_ltr_test.npy")))
    tb = TEST_B if not oof else "v8"
    B=(pool(tb,s), np.load(OUTPUT_DIR/(f"v8{TAG_B}_ltr_oof_{s}.npy" if oof else f"{tb}{TAG_B}_ltr_test.npy")))
    za, zb = zscore(A[1]), zscore(B[1])
    K=60; I=np.zeros((len(za),K),np.int64); S=np.full((len(za),K),-1e9,np.float32)
    for i in range(len(za)):
        d={}
        fa=dict(zip(A[0][i].tolist(),za[i])); fb=dict(zip(B[0][i].tolist(),zb[i]))
        ma, mb = za[i].min(), zb[i].min()
        for c in set(fa)|set(fb): d[c]=(1-w)*fa.get(c,ma)+w*fb.get(c,mb)
        top=sorted(d.items(),key=lambda t:-t[1])[:K]
        I[i,:len(top)]=[t[0] for t in top]; S[i,:len(top)]=[t[1] for t in top]
    return I,S
TEST_B = sys.argv[2] if len(sys.argv) > 2 else "v8"  # v10 = full-data final models
TAG_A = sys.argv[3] if len(sys.argv) > 3 else "xl"
TAG_B = sys.argv[4] if len(sys.argv) > 4 else "xl"
if __name__ == "__main__":
  for w in (0,0.3,0.5,0.7,1):
      r={s:recall10(*merge(s,w),gold) for s in ("valA3","valB","valA")}
      rd={s:recall10(I,dual_softmax(I,S,1.0,2.0),gold) for s in ("valA",) for I,S in [merge(s,w)]}
      print(w, " ".join(f"{s}={v:.4f}" for s,v in r.items()), f"mean={(r['valA3']+r['valB'])/2:.4f}", f"valA_dual={rd['valA']:.4f}", flush=True)
  if len(sys.argv)>1:
      w=float(sys.argv[1]); I,S=merge("test",w,False); sc=dual_softmax(I,S,1.0,2.0)
      top=np.take_along_axis(I,np.argsort(-sc,1)[:,:10],1)
      print("Saved",write_submission([x["query_id"] for x in test],[[ids[j] for j in r] for r in top],name=("v9ens_dual" if TEST_B == "v8" else f"{TEST_B}ens_dual") if TAG_A == TAG_B == "xl" else f"v12ens_{TAG_A}_{TAG_B}_dual"))
