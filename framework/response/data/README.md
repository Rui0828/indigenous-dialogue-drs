# `response/data/` — dialogue corpus + retrieval indices (not included)

This directory holds the **klokah** dialogue corpus, which is not bundled in the repo
(see [`DATA_NOTICE.md`](../../../DATA_NOTICE.md)).

To run the Response Selection stage, populate it (per `config/config.ini`) as:

```
response/data/{LANG}/{LANG}_dialogue.json        # list of dialogues; each = list of [indig, ch] pairs
response/data/{LANG}/{LANG}_index_ch/            # (optional) Lucene BM25 index over Chinese
response/data/{LANG}/{LANG}_index_indig/         # (optional) Lucene BM25 index over Indigenous text
```

Obtain the corpus from klokah as described in [`reconstruct/README.md`](../../../reconstruct/README.md),
then build the indices with pyserini if you use sparse retrieval. `{LANG}` ∈ {CAA, DDS, NSA, SJT, WDT}.
