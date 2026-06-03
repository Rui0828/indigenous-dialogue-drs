# Reconstructing the source corpus and full D_eval

The dialogue corpus is not bundled in this repo. The released evaluation set
(`data/Deval/{LANG}_eval.json`) contains the model-generated inputs plus a SHA-256 hash of each
ground-truth response. To run the retrieval/selection baselines, obtain the dialogue corpus from
klokah and then reconstruct the full D_eval.

## Step 1 — Obtain the dialogue corpus from klokah

The corpora come from the **Indigenous E-Learning Park (klokah)**, <https://web.klokah.tw/>
(situational-dialogue module). For the terms of use, refer to klokah's site (see `../DATA_NOTICE.md`).

Produce, for each language, a dialogue file with this structure:

```
data/corpus/{LANG}/{LANG}_dialogue.json
# JSON: list of dialogues; each dialogue is a list of [indigenous_sentence, chinese_translation] pairs
# LANG ∈ {CAA, DDS, NSA, SJT, WDT}
```

(`CAA` = Coastal Amis, `DDS` = Duda Seediq, `NSA` = Southern Amis, `SJT` = Siji Tayal, `WDT` = Wanda Tayal.)

## Step 2 — Fill the ground-truth responses back into D_eval

```bash
python reconstruct/fill_deval.py
```

This hashes every utterance in your local corpus and matches it against the hashes in
`data/Deval/`, writing the full evaluation set (now including `output_indig` / `output_ch`) to
`data/Deval_full/{LANG}_test_data.json`. If some items report `unmatched`, your crawled corpus
version differs from the one used in the paper (whitespace/punctuation normalization may differ).

## Step 3 — Run the baselines

```bash
export DRS_CORPUS_DIR=data/corpus
export DRS_DEVAL_DIR=data/Deval_full
python scripts/b2_bm25.py
python scripts/c1_b2_dense.py
# ...
```
