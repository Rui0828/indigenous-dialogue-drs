"""
C2 (part ii) — Fuzzy matching threshold sensitivity (R2-3).

Sweep fuzzratio_threshold in {60,70,80,90} (fuzzywuzzy 0-100; paper default 80=0.8).
Rerun the full chain on CAA x 100 instances: indig2ch translation (with the swept
threshold) -> BM25 ch-retrieval responder -> LaRQ. The only thing that varies is
the translation, which isolates the effect of the fuzzy threshold on the downstream
pipeline.

Translation: the framework IndigRetrieval (lightweight) + GPT-4o (indig2ch_v2 prompt).
Responder:   rank-bm25 reimplementation of ch-retrieval (top-30 hit utterances + their
             next sentence as candidates) + GPT-4o (choose_response_direct).
LaRQ:        the same scorer prompt as scripts/larq_eval.py + GPT-4o.

Paths follow the repo layout. The framework lives in ../framework (override with
DRS_FRAMEWORK_DIR); the klokah-derived corpus/lexicon are not bundled, rebuild them
via reconstruct/ first (override the translation data dir with DRS_TRANS_DATA_DIR).
Requires the OPENAI_API_KEY environment variable.
"""
import os
import sys
import json
import re
from concurrent.futures import ThreadPoolExecutor

import jieba
from rank_bm25 import BM25Okapi
from openai import OpenAI
from sacrebleu.metrics import CHRF

FRAMEWORK_DIR = os.environ.get("DRS_FRAMEWORK_DIR", os.path.join(os.path.dirname(__file__), "..", "framework"))
TRANS_DATA = os.environ.get("DRS_TRANS_DATA_DIR", os.path.join(FRAMEWORK_DIR, "translation", "data"))
sys.path.insert(0, FRAMEWORK_DIR)
from translation.indig2ch.sdx_retrieve import IndigRetrieval  # noqa: E402
import retrieval_common as rc  # noqa: E402

jieba.setLogLevel(20)
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "c2_fuzzy_sweep.json")
LANG = "CAA"
THRESHOLDS = [60, 70, 80, 90]
MODEL = "gpt-4o-2024-08-06"
IN_RATE, OUT_RATE = 2.50 / 1e6, 10.00 / 1e6
chrf = CHRF(word_order=2)

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# Cumulative cost; a list keeps the += safe enough under the GIL across threads.
_cost = [0.0]


def gpt_json(prompt):
    r = client.chat.completions.create(
        model=MODEL, temperature=0, max_tokens=512,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )
    u = r.usage
    _cost[0] += u.prompt_tokens * IN_RATE + u.completion_tokens * OUT_RATE
    txt = r.choices[0].message.content
    try:
        return json.loads(txt)
    except Exception:
        m = re.search(r"\{.*\}", txt, re.S)
        return json.loads(m.group()) if m else {}


# ---- prompts ----
INDIG2CH_PROMPT = open(f"{FRAMEWORK_DIR}/translation/prompts/indig2ch_v2.txt", encoding="utf-8").read()
CHOOSE_PROMPT = open(f"{FRAMEWORK_DIR}/response/prompts/choose_response_direct.txt", encoding="utf-8").read()
LARQ_PROMPT = """You are now a professional dialogue system evaluator. Your task is to evaluate the quality of the conversation between user input and system response.

## Scoring Criteria
- 2 points: The response is completely correct and the conversation is fluent and natural. The system accurately understands and responds to the user's intent.
- 1 point: The response is partially relevant but not accurate enough, or the conversation is understandable but not fluent enough.
- 0 points: The response is completely wrong or off-topic, and the conversation cannot form a meaningful interaction.

## Few-shot examples
User input: 你今天吃飯了嗎？
System response: 我已經吃過午餐了。
{{"score": 2}}

User input: 你今天吃飯了嗎？
System response: 是的，我喜歡吃飯。
{{"score": 1}}

User input: 你今天吃飯了嗎？
System response: 明天我要去看電影。
{{"score": 0}}

## Evaluation
User input: {u}
System response: {s}

## Output Format
You must and only output JSON: {{"score": X}} where X is 0, 1, or 2."""

LANG_NAME = json.load(open(f"{FRAMEWORK_DIR}/tribe_code/tribe_code2en.json", encoding="utf-8"))[LANG]


def tok_ch(s):
    return [t for t in jieba.lcut(s or "") if t.strip()]


def build_bm25():
    utt, next_map = rc.load_corpus(LANG)
    bm25 = BM25Okapi([tok_ch(u["ch"]) for u in utt])
    return utt, next_map, bm25


def candidates(pseudo_ch, utt, next_map, bm25, k=30):
    scores = bm25.get_scores(tok_ch(pseudo_ch))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    cands, seen = [], set()
    for i in ranked:
        for pair in ([utt[i]["indig"], utt[i]["ch"]], list(next_map[i]) if next_map[i] else None):
            if pair and tuple(pair) not in seen:
                seen.add(tuple(pair)); cands.append(pair)
    return cands


def make_translator(threshold):
    return IndigRetrieval(f"{TRANS_DATA}/{LANG}_sentences.json", f"{TRANS_DATA}/{LANG}_lexicon.json",
                          retrieve_sentence_num=5, fuzzratio_threshold=threshold, word_in_phrases_limit=3)


def translate(retr, all_map, indig):
    if indig in all_map:                       # corpus exact match -> precomputed (threshold-independent)
        return all_map[indig]
    examples, _ = retr.retrieve_examples(indig)
    s = indig + "." if re.search(r"[a-zA-Z0-9]$", indig) else indig
    prompt = INDIG2CH_PROMPT.format(indig_lang_name=LANG_NAME, input_sentence=s, examples=examples)
    return gpt_json(prompt).get("translation", "")


def process_one(d, retr, all_map, utt, next_map, bm25):
    pseudo = (translate(retr, all_map, d["input_indig"]) or "").strip()
    if not pseudo:
        return {"pseudo": "", "score": 0, "resp_ch": "", "chrF": 0.0}
    cands = candidates(pseudo, utt, next_map, bm25)
    sel = gpt_json(CHOOSE_PROMPT.format(indig_lang=LANG_NAME,
                                        input_sentence=f"{d['input_indig']}({pseudo})",
                                        option_sentence=cands))
    resp_ch = (sel.get("translation", "") or "").strip()
    score = 0 if not resp_ch else int(gpt_json(LARQ_PROMPT.format(u=d["input_ch"], s=resp_ch)).get("score", 0))
    return {"pseudo": pseudo, "resp_ch": resp_ch, "score": score,
            "chrF": round(chrf.sentence_score(pseudo, [d["input_ch"]]).score, 2)}


def main():
    test = rc.load_test(LANG)
    utt, next_map, bm25 = build_bm25()
    all_map = json.load(open(f"{TRANS_DATA}/{LANG}_sentences.json", encoding="utf-8"))
    results = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}

    for th in THRESHOLDS:
        key = f"thr_{th}"
        if key in results:
            print(f"[skip] {key} already done"); continue
        print(f"\n### threshold={th} ({th/100:.1f}) — translating+responding+scoring CAA×100 ...")
        retr = make_translator(th)
        rows = [None] * len(test)
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(process_one, d, retr, all_map, utt, next_map, bm25): i
                    for i, d in enumerate(test)}
            done = 0
            for fut in list(futs):
                i = futs[fut]
                try:
                    rows[i] = fut.result()
                except Exception as e:
                    rows[i] = {"pseudo": "", "resp_ch": "", "score": 0, "chrF": 0.0, "err": str(e)}
                done += 1
                if done % 20 == 0:
                    print(f"   {done}/100  (cost so far ${_cost[0]:.2f})")
        scores = [r["score"] for r in rows]
        chrfs = [r["chrF"] for r in rows if r["pseudo"]]
        results[key] = {
            "threshold": th,
            "n": len(rows),
            "LaRQ_norm": round(sum(scores) / (2 * len(scores)), 4),
            "LaRQ_raw_mean": round(sum(scores) / len(scores), 4),
            "mean_chrF_trans": round(sum(chrfs) / len(chrfs), 2) if chrfs else None,
            "empty_trans": sum(1 for r in rows if not r["pseudo"]),
            "cost_usd_cumulative": round(_cost[0], 4),
            "rows": rows,
        }
        json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        r = results[key]
        print(f"   thr={th}: LaRQ_norm={r['LaRQ_norm']}  chrF_trans={r['mean_chrF_trans']}  "
              f"empty={r['empty_trans']}  cum_cost=${r['cost_usd_cumulative']}")

    print("\n=== C2 fuzzy threshold sweep (CAA) ===")
    print(f"{'thr':>6}{'LaRQ_norm':>12}{'chrF_trans':>12}")
    for th in THRESHOLDS:
        r = results.get(f"thr_{th}")
        if r:
            print(f"{th:>6}{r['LaRQ_norm']:>12}{r['mean_chrF_trans']:>12}")
    print(f"\ntotal cost ≈ ${_cost[0]:.2f}")
    print(f"saved -> {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
