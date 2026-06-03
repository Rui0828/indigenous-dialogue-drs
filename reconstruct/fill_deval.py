"""
fill_deval.py — Using the locally obtained klokah dialogue corpus, fill back the
ground-truth response original sentences (output_indig / output_ch) missing from D_eval, matched by SHA256.

The klokah corpus is not bundled in this repo (see ../DATA_NOTICE.md); data/Deval/{LANG}_eval.json
contains only the input fields and the hashes of the outputs. Before running this script,
first obtain each language's dialogue corpus from klokah per README.md and place it at:
    data/corpus/{LANG}/{LANG}_dialogue.json   # list[ list[ [indig, ch] ] ]

Output (the full D_eval with original sentences, for use by the baselines in scripts/):
    data/Deval_full/{LANG}_test_data.json

Usage: python reconstruct/fill_deval.py
"""
import os
import json
import hashlib

LANGS = ["CAA", "DDS", "NSA", "SJT", "WDT"]
CORPUS_DIR = os.environ.get("DRS_CORPUS_DIR", "data/corpus")
DEVAL_DIR = os.environ.get("DRS_DEVAL_SAFE_DIR", "data/Deval")
OUT_DIR = os.environ.get("DRS_DEVAL_DIR", "data/Deval_full")


def sha(s):
    return hashlib.sha256((s or "").strip().encode("utf-8")).hexdigest()


def build_hash_maps(lang):
    """Return (indig_sha->indig, ch_sha->ch), scanning all utterances in the language's corpus."""
    path = f"{CORPUS_DIR}/{lang}/{lang}_dialogue.json"
    dialogue = json.load(open(path, encoding="utf-8"))
    im, cm = {}, {}
    for sec in dialogue:
        for pair in sec:
            indig, ch = pair[0], pair[1]
            im[sha(indig)] = indig
            cm[sha(ch)] = ch
    return im, cm


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for lang in LANGS:
        try:
            im, cm = build_hash_maps(lang)
        except FileNotFoundError:
            print(f"[skip] {lang}: corpus not found at {CORPUS_DIR}/{lang}/ — obtain the corpus per README first")
            continue
        recs = json.load(open(f"{DEVAL_DIR}/{lang}_eval.json", encoding="utf-8"))
        miss = 0
        for r in recs:
            oi = im.get(r["output_indig_sha256"])
            oc = cm.get(r["output_ch_sha256"])
            if oi is None or oc is None:
                miss += 1
            r["output_indig"] = oi if oi is not None else ""
            r["output_ch"] = oc if oc is not None else ""
        json.dump(recs, open(f"{OUT_DIR}/{lang}_test_data.json", "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        status = "OK" if miss == 0 else f"WARN {miss} unmatched (corpus version may differ)"
        print(f"{lang}: {len(recs)} records -> {OUT_DIR}/{lang}_test_data.json  [{status}]")
    print("\nDone. The baselines in scripts/ can be run after setting DRS_DEVAL_DIR=data/Deval_full and DRS_CORPUS_DIR=data/corpus.")


if __name__ == "__main__":
    main()
