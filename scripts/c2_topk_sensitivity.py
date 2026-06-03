"""
C2 (part i) — Retrieval candidate-count (top-k) sensitivity (R2-3).

Sweep k ∈ {1,5,10,20,30,50,100} to see the marginal diminishing returns of Recall@k, answering "how many candidates to use".
Retrieval side = $0. Reuses the deployed settings: bm25_ch_pseudo (sparse) and bgem3_ch_pseudo (dense).
(End-to-end LaRQ vs k needs an API; here we first give the free retrieval-side evidence.)
"""
import os
import json
import numpy as np
import jieba
from rank_bm25 import BM25Okapi
import retrieval_common as rc

jieba.setLogLevel(20)
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "c2_topk_sensitivity.json")
KS = [1, 5, 10, 20, 30, 50, 100]


def tok_ch(s):
    return [t for t in jieba.lcut(s or "") if t.strip()]


def recall_curve_from_ranks(rank_lists):
    """rank_lists: list[int|None] the GT retrieval rank for each example. Return {k: recall}."""
    n = len(rank_lists)
    return {k: round(sum(1 for r in rank_lists if r is not None and r + 1 <= k) / n, 4) for k in KS}


def bm25_ranks(lang):
    utt, next_map = rc.load_corpus(lang)
    bm25 = BM25Okapi([tok_ch(u["ch"]) for u in utt])
    out = []
    for d in rc.load_test(lang):
        scores = bm25.get_scores(tok_ch(d["pseudo_input_ch"]))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out.append(rc.gt_first_rank(ranked, next_map, d["output_indig"], d["output_ch"]))
    return out


def dense_ranks(lang, model):
    utt, next_map = rc.load_corpus(lang)
    test = rc.load_test(lang)
    ce = model.encode([u["ch"] for u in utt], batch_size=64, convert_to_numpy=True, normalize_embeddings=True)
    qe = model.encode([d["pseudo_input_ch"] for d in test], batch_size=64, convert_to_numpy=True, normalize_embeddings=True)
    sims = qe @ ce.T
    out = []
    for qi, d in enumerate(test):
        ranked = np.argsort(-sims[qi]).tolist()
        out.append(rc.gt_first_rank(ranked, next_map, d["output_indig"], d["output_ch"]))
    return out


def main():
    results = {"_K": KS, "bm25_ch_pseudo": {}, "bgem3_ch_pseudo": {}}

    print("### sparse: bm25_ch_pseudo — Recall@k vs k")
    print(f"{'Lang':<6}" + "".join(f"{('@'+str(k)):>8}" for k in KS))
    bm_avg = {k: [] for k in KS}
    for lang in rc.LANGS:
        curve = recall_curve_from_ranks(bm25_ranks(lang))
        results["bm25_ch_pseudo"][lang] = curve
        print(f"{lang:<6}" + "".join(f"{curve[k]:>8}" for k in KS))
        for k in KS:
            bm_avg[k].append(curve[k])
    avg = {k: round(float(np.mean(bm_avg[k])), 4) for k in KS}
    results["bm25_ch_pseudo"]["_avg"] = avg
    print(f"{'AVG':<6}" + "".join(f"{avg[k]:>8}" for k in KS))

    # dense (requires loading BGE-M3)
    try:
        from sentence_transformers import SentenceTransformer
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print("\n### loading BAAI/bge-m3 for dense curve ...")
        model = SentenceTransformer("BAAI/bge-m3", device=dev)
        print("### dense: bgem3_ch_pseudo — Recall@k vs k")
        print(f"{'Lang':<6}" + "".join(f"{('@'+str(k)):>8}" for k in KS))
        bg_avg = {k: [] for k in KS}
        for lang in rc.LANGS:
            curve = recall_curve_from_ranks(dense_ranks(lang, model))
            results["bgem3_ch_pseudo"][lang] = curve
            print(f"{lang:<6}" + "".join(f"{curve[k]:>8}" for k in KS))
            for k in KS:
                bg_avg[k].append(curve[k])
        avg = {k: round(float(np.mean(bg_avg[k])), 4) for k in KS}
        results["bgem3_ch_pseudo"]["_avg"] = avg
        print(f"{'AVG':<6}" + "".join(f"{avg[k]:>8}" for k in KS))
    except Exception as e:
        print(f"[dense skipped] {e}")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nsaved -> {os.path.abspath(OUT)}")
    # marginal diminishing-returns summary
    a = results["bm25_ch_pseudo"]["_avg"]
    print(f"\n[marginal] BM25 avg: @10={a[10]} @30={a[30]} @50={a[50]} @100={a[100]}  "
          f"(@30→@50 gain={round(a[50]-a[30],4)}, @50→@100 gain={round(a[100]-a[50],4)})")


if __name__ == "__main__":
    main()
