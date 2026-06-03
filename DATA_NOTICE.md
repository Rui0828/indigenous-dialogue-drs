# Data and Licensing

**Code and model-generated artifacts** — the source code (`scripts/`, `reconstruct/`, `framework/`)
and the model-generated fields of the evaluation set (`input_indig`, `input_ch`, `pseudo_input_ch`,
LaRQ scores) are released under the MIT License (see [`LICENSE`](LICENSE)).

**Source language data** — the Indigenous-language dialogue corpus and lexicon come from the
Indigenous E-Learning Park (klokah), <https://web.klokah.tw/>, maintained by the Indigenous Languages
Research and Development Foundation. We do not bundle this corpus in the repository; to run the full
pipeline, obtain it from klokah and use `reconstruct/` to rebuild the data locally. For the terms of
use of klokah's content, please refer to klokah's site: <https://web.klokah.tw/creativeCommons/>.

The released `D_eval` ships the model-generated inputs together with SHA-256 hashes of the
ground-truth responses; `reconstruct/fill_deval.py` restores the responses from your local copy of
the corpus. Please acknowledge klokah / the Indigenous Languages Research and Development Foundation
as the source of the language materials.
