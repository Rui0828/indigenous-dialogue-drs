# Data and Licensing

## Source language data

The Indigenous-language dialogue corpus and lexicon come from the Indigenous E-Learning Park
(klokah), <https://web.klokah.tw/>, maintained by the Indigenous Languages Research and Development
Foundation (財團法人原住民族語言研究發展基金會). This repository does **not** bundle that corpus.
To run the full pipeline, obtain it from klokah and rebuild the data locally with
[`reconstruct/`](reconstruct/).

Two klokah modules are used, and they are **not** under the same terms:

| Module | Terms |
|---|---|
| 情境族語 (situational dialogue), <https://web.klokah.tw/dialogue/index.php> | CC BY-NC-SA 4.0 |
| 十二年國教課程原住民族語文教材 (12-year Basic Education Indigenous language teaching materials) | Not covered by Creative Commons. Permission must be obtained from the Ministry of Education (教育部). |

klokah's full terms are at <https://web.klokah.tw/creativeCommons/>. Clause 9 of that page lists the
categories excluded from the Creative Commons grant, and the 12-year Basic Education materials are
one of them. **If you use that portion of the corpus, you need to obtain permission from the
Ministry of Education yourself.**

For the CC BY-NC-SA 4.0 portion, klokah specifies the attribution format, which must include the
full site name and the source URL:

> 資料來源-原住民族語E樂園由財團法人原住民族語言研究發展基金會 製作，以創用CC 姓名標示-非商業性-相同方式分享 4.0國際授權條款釋出。(http://web.klokah.tw/dialogue/index.php)

CC BY-NC-SA 4.0 also means no commercial use, and any adaptation must be redistributed under the
same licence.

## What this repository distributes

**Code** — `scripts/`, `framework/`, and `reconstruct/` are released under the MIT License
(see [`LICENSE`](LICENSE)). The MIT grant covers the code only, not the evaluation data.

**Evaluation set** — `data/Deval/{LANG}_eval.json` holds, per item:

| Field | What it is | Terms |
|---|---|---|
| `input_indig`, `input_ch`, `pseudo_input_ch` | pipeline-generated user inputs and their translations | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), to respect the ShareAlike terms of the source corpus |
| `output_indig_sha256`, `output_ch_sha256` | SHA-256 hashes of the ground-truth responses | the response text itself is not distributed here |
| `translation_time`, `translation_cost`, LaRQ scores | measurements | MIT |

The ground-truth responses are never shipped as text. `reconstruct/fill_deval.py` restores them by
matching hashes against your own copy of the corpus.

The generated input fields are produced by our pipeline, but because Stage 1 retrieves from the
corpus, a small number of them coincide verbatim with utterances in the source material. Where that
happens, the terms of the source apply to those sentences, and the licence stated above covers only
our own generated content.
