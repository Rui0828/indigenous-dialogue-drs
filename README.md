# indigenous-dialogue-drs

*A pivot-translation + LLM-based Dialogue Response Selection (DRS) framework and benchmark
(LaRQ + D_eval) for five low-resource Taiwan Indigenous (Formosan) languages.*

This repository provides the code, the evaluation set (`D_eval`), the LaRQ scoring metric, and
reference baselines (stage-wise analysis, cross-lingual retrieval, error propagation, and
hyperparameter sensitivity) for our framework for LLM-assisted dialogue response selection in
low-resource Taiwan Indigenous (Formosan) languages.

Languages: **CAA** Coastal Amis · **DDS** Duda Seediq · **NSA** Southern Amis · **SJT** Siji Tayal · **WDT** Wanda Tayal.

## Paper

En-Te Chang, Chen-Jui Yu, and Yao-Chung Fan. 2026. **An LLM-Assisted Framework for Response
Selection in Low-Resource Language Dialogue: A Case Study on Taiwan Indigenous Languages.**
*ACM Transactions on Asian and Low-Resource Language Information Processing* (Just Accepted).
DOI: <https://doi.org/10.1145/3845610>

Open access under CC BY 4.0. Received 09 December 2025, revised 17 June 2026, accepted
22 August 2026, online 14 September 2026.

## Data

The Indigenous-language corpus is not bundled in this repo; it comes from **klokah**
(<https://web.klokah.tw/>). The released `D_eval` ships the model-generated inputs plus SHA-256
hashes of the ground-truth responses, which are restored from your own copy of the corpus (see
[`reconstruct/`](reconstruct/)). For the corpus terms of use, refer to klokah; see
[`DATA_NOTICE.md`](DATA_NOTICE.md).

## Layout

```
framework/               the proposed two-stage DRS pipeline (the method in the paper)
  translation/indig2ch/    Stage 1: On-the-fly Translation (Soundex + BLCS + lexicon matching)
  translation/ch2indig/    reverse translation (KNN embedding) used to build evaluation data
  response/responser.py    Stage 2: response retrieval (BM25 / dense) + LLM selection (+ optional clustering)
  llm/                     LLM wrappers (GPT / Claude / Gemini / Ollama) + factory + cost tracking
  API.py                   FastAPI service (/ch2indig, /indig2ch, /indigRindig)
  config/, tribe_code/, prompts/   configuration, language-code maps, prompt templates
scripts/                 baselines & analysis (MIT)
  retrieval_common.py      shared retrieval-recall harness (next-sentence candidate logic)
  b1_translation_quality.py  Stage-1 translation quality (chrF++ / BLEU)
  b2_bm25.py                 Stage-2 sparse retrieval recall (BM25, pivot / oracle / indig)
  c1_b2_dense.py             dense + cross-lingual retrieval (BGE-M3 / LaBSE / mBERT / mE5)
  c2_topk_sensitivity.py     retrieval candidate-count (top-k) sensitivity
  c2_fuzzy_sweep.py          fuzzy-matching threshold sensitivity (end-to-end, GPT-4o)
  c3_mt_translation.py       training-based translation baseline (mT5-base LoRA)
  b3_error_propagation.py    translation -> retrieval -> LaRQ error propagation
  larq_eval.py               standalone LaRQ scorer (GPT-4o)
data/Deval/              released evaluation set (inputs + response hashes)
reconstruct/             obtain corpus from klokah + fill ground-truth responses back
```

The `framework/` code is the actual method proposed in the paper. The Indigenous-language corpora it
operates on (`framework/response/data/`, `framework/translation/data/`) are **not** shipped — obtain
them from klokah (see [`reconstruct/`](reconstruct/)) and place them as documented in those folders'
`README.md`. Copy `framework/.env.example` to `framework/.env` and fill in API keys.

## Quickstart

```bash
pip install -r requirements.txt

# 1) Stage-1 translation quality runs directly on the released D_eval (no corpus needed):
python scripts/b1_translation_quality.py        # reads data/Deval/*_eval.json

# 2) For retrieval / selection baselines, reconstruct the corpus + full D_eval first:
#    see reconstruct/README.md, then:
export DRS_CORPUS_DIR=data/corpus
export DRS_DEVAL_DIR=data/Deval_full
python scripts/b2_bm25.py
python scripts/c1_b2_dense.py
python scripts/c2_topk_sensitivity.py

# 3) Training-based translation baseline (local GPU, no API):
python scripts/c3_mt_translation.py CAA DDS NSA SJT WDT
```

LaRQ scoring needs an OpenAI key:

```bash
export OPENAI_API_KEY=...
python scripts/larq_eval.py path/to/responder_outputs.json

# The fuzzy-threshold sweep runs the full translate -> retrieve -> LaRQ chain end-to-end
# (needs the reconstructed translation data and an OpenAI key):
python scripts/c2_fuzzy_sweep.py
```

## Citation

If you use this benchmark or code, please cite our paper. For the language materials, follow the
attribution and licensing terms in [`DATA_NOTICE.md`](DATA_NOTICE.md).

```bibtex
@article{chang2026llm,
  author    = {Chang, En-Te and Yu, Chen-Jui and Fan, Yao-Chung},
  title     = {An LLM-Assisted Framework for Response Selection in Low-Resource Language Dialogue: A Case Study on Taiwan Indigenous Languages},
  journal   = {ACM Transactions on Asian and Low-Resource Language Information Processing},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  year      = {2026},
  issn      = {2375-4702},
  doi       = {10.1145/3845610},
  url       = {https://doi.org/10.1145/3845610},
  note      = {Just Accepted}
}
```

The article is in ACM's *Just Accepted* stage, so volume, issue, and page numbers are not yet
assigned. Re-export the citation from the ACM Digital Library once the version of record appears.

## License

Code (`scripts/`, `framework/`, `reconstruct/`): see [`LICENSE`](LICENSE).
Everything about the language data: see [`DATA_NOTICE.md`](DATA_NOTICE.md).
