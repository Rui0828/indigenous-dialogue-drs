"""
larq_eval.py — LaRQ (LLM-guided Response Quality) scorer (standalone).

Scores a responder output file. Each record must contain the user's Chinese input and the system response in Chinese, e.g.:
    {"input_ch": "...", "response_ch": "..."}   (or the {"direct": {"translation": "..."}} structure)
GPT-4o scores on a 0/1/2 three-level scale and writes back "score". Requires the OPENAI_API_KEY environment variable.

Usage: python scripts/larq_eval.py path/to/results.json
"""
import os
import re
import sys
import json
from openai import OpenAI

MODEL = os.environ.get("LARQ_MODEL", "gpt-4o-2024-08-06")
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

PROMPT = """You are now a professional dialogue system evaluator. Your task is to evaluate the quality of the conversation between user input and system response.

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


def get_score(user_ch, sys_ch):
    if not (sys_ch or "").strip():
        return 0
    r = client.chat.completions.create(
        model=MODEL, temperature=0, max_tokens=16,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": PROMPT.format(u=user_ch, s=sys_ch)}],
    )
    txt = r.choices[0].message.content
    m = re.search(r'"score"\s*:\s*([0-2])', txt)
    return int(m.group(1)) if m else 0


def response_ch_of(rec):
    """Supports two formats: flat {response_ch} or paper result {direct:{translation}}."""
    if isinstance(rec.get("response_ch"), str):
        return rec["response_ch"]
    for v in ("direct", "id", "reason"):
        if isinstance(rec.get(v), dict) and rec[v].get("translation"):
            return rec[v]["translation"]
    return ""


def main():
    if len(sys.argv) < 2:
        print("usage: python scripts/larq_eval.py <results.json>")
        sys.exit(1)
    path = sys.argv[1]
    data = json.load(open(path, encoding="utf-8"))
    total = 0
    for rec in data:
        s = get_score(rec.get("input_ch", ""), response_ch_of(rec))
        rec["score"] = s
        total += s
    json.dump(data, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    n = len(data)
    print(f"{path}: mean LaRQ raw = {total/n:.3f}  normalized = {total/(2*n):.3f}  (n={n})")


if __name__ == "__main__":
    main()
