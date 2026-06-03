"""
B2 — Sparse (BM25) retrieval recall.

Three settings:
  bm25_ch_pseudo : Chinese index, query = pseudo_input_ch (deployment-realistic, includes translation error) <- paper main setting
  bm25_ch_oracle : Chinese index, query = input_ch (GT Chinese, oracle translation) -> isolates translation error (feeds B3)
  bm25_indig     : indigenous-language index, query = input_indig (no-translation sparse baseline)

Chinese segmentation uses jieba (the paper used udicOpenData, with similar effect; here we choose a standard reproducible option, as noted).
Indigenous languages are in romanized form, tokenized on non-alphanumeric characters.
"""
import re
import json
import os
import jieba
from rank_bm25 import BM25Okapi
import retrieval_common as rc

jieba.setLogLevel(20)
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "b2_bm25.json")


def tok_ch(s):
    return [t for t in jieba.lcut(s or "") if t.strip()]


def tok_indig(s):
    return [t for t in re.split(r"[^A-Za-z0-9’'ʼ]+", (s or "").lower()) if t]


def build_ranker(lang, field, tok):
    utt, _ = rc.load_corpus(lang)
    corpus_tokens = [tok(u[field]) for u in utt]
    bm25 = BM25Okapi(corpus_tokens)

    def rank_fn(d, _utt, _query_field):
        scores = bm25.get_scores(tok(d[_query_field]))
        return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    return rank_fn


SETTINGS = [
    ("bm25_ch_pseudo", "ch", tok_ch, "pseudo_input_ch"),
    ("bm25_ch_oracle", "ch", tok_ch, "input_ch"),
    ("bm25_indig", "indig", tok_indig, "input_indig"),
]


def main():
    results = {}
    for name, field, tok, qfield in SETTINGS:
        results[name] = {}
        print(f"\n### {name}  (index={field}, query={qfield})")
        print(f"{'Lang':<6}{'R@1':>7}{'R@5':>7}{'R@10':>7}{'R@30':>7}{'MRR':>8}{'found':>8}")
        agg = {k: 0.0 for k in ["R@1", "R@5", "R@10", "R@30", "MRR", "found_rate"]}
        for lang in rc.LANGS:
            rank_fn = build_ranker(lang, field, tok)
            res = rc.evaluate(lang, lambda d, u: rank_fn(d, u, qfield))
            results[name][lang] = res
            print(f"{lang:<6}{res['R@1']:>7}{res['R@5']:>7}{res['R@10']:>7}"
                  f"{res['R@30']:>7}{res['MRR']:>8}{res['found_rate']:>8}")
            for k in agg:
                agg[k] += res[k if k != "found_rate" else "found_rate"]
        avg = {k: round(v / len(rc.LANGS), 4) for k, v in agg.items()}
        results[name]["_avg"] = avg
        print(f"{'AVG':<6}{avg['R@1']:>7}{avg['R@5']:>7}{avg['R@10']:>7}"
              f"{avg['R@30']:>7}{avg['MRR']:>8}{avg['found_rate']:>8}")

    # recall-ceiling diagnostic
    print("\n### reachability ceiling (rate at which GT response is reachable)")
    results["_reachable"] = {}
    for lang in rc.LANGS:
        hit, tot = rc.reachable(lang)
        results["_reachable"][lang] = round(hit / tot, 4)
        print(f"{lang}: {hit}/{tot} = {hit/tot:.3f}")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nsaved -> {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
