"""
Shared module for B2 / C1 retrieval recall.

Paper retrieval mechanism (see aboriginal_API/response/responser.py::_retrieve_response):
  1. index each doc = a single utterance (one sentence in the dialogue)
  2. retrieve the top-k similar utterances
  3. candidate response pool = the "next sentence" of each hit utterance
  4. LLM selects a response from the candidate pool; ground-truth response = output_indig/output_ch

So the retrieval-stage "accuracy" = whether the ground-truth response falls within
the "next-sentence set of the top-k hit utterances". This module reconstructs that logic
(without depending on Lucene/Java); given any ranker (BM25 / dense embedding), it computes Recall@k and MRR.
"""
import os
import json

LANGS = ["CAA", "DDS", "NSA", "SJT", "WDT"]
# Paths can be overridden by environment variables. Default to the reconstructed local data (see reconstruct/README.md):
#   DRS_CORPUS_DIR : klokah dialogue corpus, per language {LANG}/{LANG}_dialogue.json
#   DRS_DEVAL_DIR  : full D_eval (with output_*), per language {LANG}_test_data.json (produced by fill_deval.py)
# The klokah corpus is not bundled; obtain it and rebuild the data via reconstruct/ before running.
DATA_DIR = os.environ.get("DRS_CORPUS_DIR", "data/corpus")
TEST_DIR = os.environ.get("DRS_DEVAL_DIR", "data/Deval_full")
K_LIST = [1, 5, 10, 20, 30]


def load_corpus(lang):
    """Return (utterances, next_map).
    utterances: list[dict(section, idx, indig, ch)]; the order is the ranker's doc id.
    next_map[i] = (indig, ch) of the next sentence, or None if this is the last sentence of the section.
    """
    dialogue = json.load(open(f"{DATA_DIR}/{lang}/{lang}_dialogue.json", encoding="utf-8"))
    utt, next_map = [], []
    for s, sec in enumerate(dialogue):
        for i, pair in enumerate(sec):
            indig, ch = pair[0], pair[1]
            utt.append({"section": s, "idx": i, "indig": indig, "ch": ch})
            nxt = sec[i + 1] if i + 1 < len(sec) else None
            next_map.append((nxt[0], nxt[1]) if nxt else None)
    return utt, next_map


def load_test(lang):
    return json.load(open(f"{TEST_DIR}/{lang}_test_data.json", encoding="utf-8"))


def gt_first_rank(ranked_doc_ids, next_map, gt_indig, gt_ch):
    """In the sorted utterance doc id sequence, find the retrieval rank (0-based) of the
    first one whose next-sentence == ground-truth response. Return None if not found."""
    gt_indig = (gt_indig or "").strip()
    gt_ch = (gt_ch or "").strip()
    for rank, doc_id in enumerate(ranked_doc_ids):
        nxt = next_map[doc_id]
        if nxt is None:
            continue
        if nxt[0].strip() == gt_indig and nxt[1].strip() == gt_ch:
            return rank
    return None


def reachable(lang):
    """Recall-ceiling diagnostic: how many ground-truth responses can be reached as the next-sentence
    of some utterance in the corpus (i.e. exist at idx>=1 in some section)."""
    utt, next_map = load_corpus(lang)
    next_set = set(n for n in next_map if n is not None)
    test = load_test(lang)
    hit = 0
    for d in test:
        if (d["output_indig"].strip(), d["output_ch"].strip()) in {
            (a.strip(), b.strip()) for (a, b) in next_set
        }:
            hit += 1
    return hit, len(test)


def evaluate(lang, rank_fn):
    """rank_fn(query_payload, utterances) -> ranked list of doc_ids (highest score first).
    query_payload is a test record dict; each method picks the fields it needs as the query.
    Return dict: recall@k, MRR, found rate, n."""
    utt, next_map = load_corpus(lang)
    test = load_test(lang)
    recall = {k: 0 for k in K_LIST}
    rr_sum, found, n = 0.0, 0, 0
    for d in test:
        ranked = rank_fn(d, utt)
        r = gt_first_rank(ranked, next_map, d["output_indig"], d["output_ch"])
        n += 1
        if r is not None:
            found += 1
            rr_sum += 1.0 / (r + 1)
            for k in K_LIST:
                if r + 1 <= k:
                    recall[k] += 1
    return {
        "n": n,
        "found_rate": round(found / n, 4),
        "MRR": round(rr_sum / n, 4),
        **{f"R@{k}": round(recall[k] / n, 4) for k in K_LIST},
    }
