# `translation/data/` — translation corpora (not included)

This directory holds the **klokah** example sentences, lexicon, and their embeddings, which are not
bundled in the repo (see [`DATA_NOTICE.md`](../../../DATA_NOTICE.md)).

To run the On-the-fly Translation stage, populate it (per `config/config.ini`) with the
per-language sentence/lexicon files (and, for dense lexicon matching, their `.npy` embeddings).
Obtain the source content from klokah as described in
[`reconstruct/README.md`](../../../reconstruct/README.md). `{LANG}` ∈ {CAA, DDS, NSA, SJT, WDT}.
