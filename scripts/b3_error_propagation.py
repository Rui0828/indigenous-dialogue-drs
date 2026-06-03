"""
B3 — Translation → Retrieval → LaRQ error-propagation analysis (R3-4)

Per-example alignment (result/*.json aligned to test_data by index):
  - translation quality : chrF++(pseudo_input_ch vs input_ch)              [Stage 1]
  - retrieval result    : GT response rank / hit@30 under bm25_ch_pseudo   [Stage 2, consistent with the result-generation setting]
  - final LaRQ          : average score (0~2) of 7 models × (direct,id,reason) in result/*.json

Analysis: Spearman correlation + bucketing (LaRQ gap between retrieval hit vs miss, downstream performance by translation-quality quartile).
$0, no API calls.
"""
import os
import re
import glob
import json
import jieba
import numpy as np
from scipy.stats import spearmanr
from sacrebleu.metrics import CHRF
from rank_bm25 import BM25Okapi
import retrieval_common as rc

jieba.setLogLevel(20)
RESULT_DIR = os.environ.get("DRS_RESULT_DIR", "data/result")  # LaRQ-scored responder outputs (produced by rerunning yourself)
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "b3_error_propagation.json")
MODELS = ["claude", "gpt", "gemini", "qwen2.5-72b", "llama-3.3-70b", "gemma3-27b", "deepseek-r1-32b"]
VARIANTS = ["direct", "id", "reason"]
chrf = CHRF(word_order=2)


def tok_ch(s):
    return [t for t in jieba.lcut(s or "") if t.strip()]


def canonical_result(lang, model):
    """Pick the highest-suffix version: _final_final > _final > base."""
    for suf in ["_final_final", "_final", ""]:
        p = f"{RESULT_DIR}/{lang}/{lang}_{model}{suf}.json"
        if os.path.exists(p):
            return p
    return None


def bm25_ranks(lang):
    """Return list[int|None]: the GT response rank (0-based) under bm25_ch_pseudo for each test example."""
    utt, next_map = rc.load_corpus(lang)
    bm25 = BM25Okapi([tok_ch(u["ch"]) for u in utt])
    test = rc.load_test(lang)
    ranks = []
    for d in test:
        scores = bm25.get_scores(tok_ch(d["pseudo_input_ch"]))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        ranks.append(rc.gt_first_rank(ranked, next_map, d["output_indig"], d["output_ch"]))
    return ranks


def per_example_larq(lang, n):
    """Return list[float|None]: the average LaRQ (0~2) over 7 models × 3 variants for each index."""
    # scores_by_idx[i] = list of scores
    acc = [[] for _ in range(n)]
    used = []
    for m in MODELS:
        p = canonical_result(lang, m)
        if not p:
            continue
        used.append(os.path.basename(p))
        data = json.load(open(p, encoding="utf-8"))
        for i, rec in enumerate(data[:n]):
            for v in VARIANTS:
                s = rec.get(v, {}).get("score")
                if isinstance(s, (int, float)):
                    acc[i].append(float(s))
    larq = [float(np.mean(a)) if a else None for a in acc]
    return larq, used


def analyze(lang):
    test = rc.load_test(lang)
    n = len(test)
    chrf_scores = [chrf.sentence_score(d["pseudo_input_ch"], [d["input_ch"]]).score for d in test]
    ranks = bm25_ranks(lang)
    hit30 = [(r is not None and r < 30) for r in ranks]
    larq, used = per_example_larq(lang, n)

    # filter out indices without a LaRQ
    idx = [i for i in range(n) if larq[i] is not None]
    chrf_v = np.array([chrf_scores[i] for i in idx])
    hit_v = np.array([1.0 if hit30[i] else 0.0 for i in idx])
    larq_v = np.array([larq[i] for i in idx])

    def sp(a, b):
        if len(set(a)) < 2 or len(set(b)) < 2:
            return None
        rho, p = spearmanr(a, b)
        return {"rho": round(float(rho), 3), "p": round(float(p), 4)}

    # bucketing: LaRQ for retrieval hit vs miss
    larq_hit = larq_v[hit_v == 1]
    larq_miss = larq_v[hit_v == 0]

    # downstream by translation-quality quartile
    q = np.quantile(chrf_v, [0.25, 0.5, 0.75])
    buckets = {}
    edges = [(-1, q[0]), (q[0], q[1]), (q[1], q[2]), (q[2], 1e9)]
    for bi, (lo, hi) in enumerate(edges):
        mask = (chrf_v > lo) & (chrf_v <= hi)
        if mask.sum() == 0:
            continue
        buckets[f"Q{bi+1}"] = {
            "chrF_range": [round(float(chrf_v[mask].min()), 1), round(float(chrf_v[mask].max()), 1)],
            "n": int(mask.sum()),
            "hit@30": round(float(hit_v[mask].mean()), 3),
            "LaRQ": round(float(larq_v[mask].mean()), 3),
        }

    return {
        "n_eval": len(idx),
        "result_files": used,
        "mean_chrF": round(float(chrf_v.mean()), 2),
        "hit@30_rate": round(float(hit_v.mean()), 3),
        "mean_LaRQ": round(float(larq_v.mean()), 3),
        "spearman": {
            "chrF~LaRQ": sp(chrf_v, larq_v),
            "chrF~hit@30": sp(chrf_v, hit_v),
            "hit@30~LaRQ": sp(hit_v, larq_v),
        },
        "retrieval_bucket": {
            "hit@30": {"n": int((hit_v == 1).sum()), "mean_LaRQ": round(float(larq_hit.mean()), 3) if len(larq_hit) else None},
            "miss@30": {"n": int((hit_v == 0).sum()), "mean_LaRQ": round(float(larq_miss.mean()), 3) if len(larq_miss) else None},
        },
        "translation_quartile": buckets,
    }


def main():
    results = {}
    for lang in rc.LANGS:
        print(f"\n### {lang}")
        r = analyze(lang)
        results[lang] = r
        print(f"  mean chrF={r['mean_chrF']}  hit@30={r['hit@30_rate']}  mean LaRQ={r['mean_LaRQ']}  (n={r['n_eval']})")
        print(f"  Spearman  chrF~LaRQ={r['spearman']['chrF~LaRQ']}  "
              f"chrF~hit@30={r['spearman']['chrF~hit@30']}  hit@30~LaRQ={r['spearman']['hit@30~LaRQ']}")
        rb = r["retrieval_bucket"]
        print(f"  Retrieval: hit@30 LaRQ={rb['hit@30']['mean_LaRQ']} (n={rb['hit@30']['n']})  "
              f"vs miss LaRQ={rb['miss@30']['mean_LaRQ']} (n={rb['miss@30']['n']})")
        for qn, qb in r["translation_quartile"].items():
            print(f"    {qn} chrF{qb['chrF_range']} n={qb['n']}: hit@30={qb['hit@30']} LaRQ={qb['LaRQ']}")

    # pooled across languages
    print("\n### POOLED (5 langs)")
    allc, allh, alll = [], [], []
    for lang in rc.LANGS:
        test = rc.load_test(lang)
        n = len(test)
        cs = [chrf.sentence_score(d["pseudo_input_ch"], [d["input_ch"]]).score for d in test]
        ranks = bm25_ranks(lang)
        h = [1.0 if (r is not None and r < 30) else 0.0 for r in ranks]
        lq, _ = per_example_larq(lang, n)
        for i in range(n):
            if lq[i] is not None:
                allc.append(cs[i]); allh.append(h[i]); alll.append(lq[i])
    allc, allh, alll = np.array(allc), np.array(allh), np.array(alll)
    pooled = {
        "n": len(allc),
        "spearman": {
            "chrF~LaRQ": [round(float(x), 4) for x in spearmanr(allc, alll)],
            "chrF~hit@30": [round(float(x), 4) for x in spearmanr(allc, allh)],
            "hit@30~LaRQ": [round(float(x), 4) for x in spearmanr(allh, alll)],
        },
        "retrieval_bucket": {
            "hit@30": {"n": int(allh.sum()), "mean_LaRQ": round(float(alll[allh == 1].mean()), 3)},
            "miss@30": {"n": int((allh == 0).sum()), "mean_LaRQ": round(float(alll[allh == 0].mean()), 3)},
        },
    }
    results["_pooled"] = pooled
    print(f"  n={pooled['n']}")
    print(f"  Spearman chrF~LaRQ={pooled['spearman']['chrF~LaRQ']}  "
          f"chrF~hit@30={pooled['spearman']['chrF~hit@30']}  hit@30~LaRQ={pooled['spearman']['hit@30~LaRQ']}")
    print(f"  Retrieval hit@30 LaRQ={pooled['retrieval_bucket']['hit@30']['mean_LaRQ']} "
          f"vs miss LaRQ={pooled['retrieval_bucket']['miss@30']['mean_LaRQ']}")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nsaved -> {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
