"""
B1 — Stage-wise translation quality evaluation (R2-1)

For each language's D_eval, compute chrF++ / BLEU of pseudo_input_ch (Stage-1 translation output)
vs input_ch (Chinese ground truth). The data is pre-computed in test_data; $0, no API calls.

Outputs results/b1_translation_quality.json and prints a per-language + overall table.
"""
import json
import glob
import os
from sacrebleu.metrics import CHRF, BLEU

TEST_DIR = os.environ.get("DRS_DEVAL_DIR", "data/Deval")  # B1 only uses input_ch/pseudo_input_ch, so the safe D_eval suffices
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "b1_translation_quality.json")

# chrF++ = chrF with word ngram order 2 (sacrebleu convention)
chrf = CHRF(word_order=2)   # chrF++
bleu = BLEU(tokenize="zh", effective_order=True)  # Chinese needs the zh tokenizer for character-level segmentation; enable effective_order for short sentences


def score_file(path):
    data = json.load(open(path, encoding="utf-8"))
    hyps, refs = [], []
    per_sent = []
    for d in data:
        h = (d.get("pseudo_input_ch") or "").strip()
        r = (d.get("input_ch") or "").strip()
        if not h or not r:
            continue
        hyps.append(h)
        refs.append(r)
        per_sent.append({
            "chrF++": round(chrf.sentence_score(h, [r]).score, 2),
            "BLEU": round(bleu.sentence_score(h, [r]).score, 2),
        })
    corpus_chrf = chrf.corpus_score(hyps, [refs]).score
    corpus_bleu = bleu.corpus_score(hyps, [refs]).score
    return {
        "n": len(hyps),
        "chrF++": round(corpus_chrf, 2),
        "BLEU": round(corpus_bleu, 2),
        "per_sent": per_sent,
    }


def main():
    results = {}
    files = sorted(glob.glob(os.path.join(TEST_DIR, "*_eval.json")))
    for f in files:
        lang = os.path.basename(f).split("_")[0]
        results[lang] = score_file(f)

    # overall = micro average (compute the corpus score over all sentences together)
    all_h, all_r = [], []
    for f in files:
        for d in json.load(open(f, encoding="utf-8")):
            h = (d.get("pseudo_input_ch") or "").strip()
            r = (d.get("input_ch") or "").strip()
            if h and r:
                all_h.append(h)
                all_r.append(r)
    results["_overall_micro"] = {
        "n": len(all_h),
        "chrF++": round(chrf.corpus_score(all_h, [all_r]).score, 2),
        "BLEU": round(bleu.corpus_score(all_h, [all_r]).score, 2),
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print(f"\n{'Lang':<8}{'N':>5}{'chrF++':>10}{'BLEU':>10}")
    print("-" * 33)
    for lang in ["CAA", "DDS", "NSA", "SJT", "WDT"]:
        r = results[lang]
        print(f"{lang:<8}{r['n']:>5}{r['chrF++']:>10}{r['BLEU']:>10}")
    o = results["_overall_micro"]
    print("-" * 33)
    print(f"{'ALL':<8}{o['n']:>5}{o['chrF++']:>10}{o['BLEU']:>10}")
    print(f"\nsaved -> {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
