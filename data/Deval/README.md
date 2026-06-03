# D_eval — evaluation set (release form)

100 instances per language for five low-resource Taiwan Indigenous (Formosan) languages:
`CAA` (Coastal Amis), `DDS` (Duda Seediq), `NSA` (Southern Amis), `SJT` (Siji Tayal), `WDT` (Wanda Tayal).

The ground-truth response sentences are not bundled here — they are provided as SHA-256 hashes and
restored locally from your own copy of the klokah corpus via
[`../../reconstruct/fill_deval.py`](../../reconstruct/fill_deval.py). See
[`../../DATA_NOTICE.md`](../../DATA_NOTICE.md) for data sourcing and licensing.

## Fields (`{LANG}_eval.json`, list of objects)

| field | meaning | origin |
|---|---|---|
| `input_indig` | simulated user input (low-resource language) | model-generated paraphrase |
| `input_ch` | Chinese ground-truth meaning of the user input | model-generated |
| `pseudo_input_ch` | Stage-1 on-the-fly translation output (pivot Chinese) | model-generated |
| `output_indig_sha256` | SHA-256 of the ground-truth response (Indigenous) | hash of klokah corpus sentence |
| `output_ch_sha256` | SHA-256 of the ground-truth response (Chinese) | hash of klokah corpus sentence |
| `translation_time`, `translation_cost` | Stage-1 translation API bookkeeping | — |

After running `reconstruct/fill_deval.py`, the full set in `data/Deval_full/{LANG}_test_data.json`
additionally contains `output_indig` and `output_ch` (the reconstructed ground-truth response).

Hashing convention: `sha256(sentence.strip().encode("utf-8"))`.
