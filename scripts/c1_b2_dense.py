"""
B2 dense + C1 cross-lingual dense retrieval recall.

For each (model, field, query) combination, batch-encode the corpus utterances and queries,
sort by cosine similarity, and apply the next-sentence recall logic from retrieval_common.

Settings (R3-3 core ablation: same multilingual model, indig directly vs ch pivot):
  bgem3_ch_pseudo  : BGE-M3, ch index, query=pseudo_input_ch    <- paper dense main setting (B2)
  labse_indig      : LaBSE, indig index, query=input_indig       <- C1 direct cross-lingual
  labse_ch_pseudo  : LaBSE, ch index, query=pseudo_input_ch      <- control (pivot, same model)
  me5_indig        : mE5-large, indig index, query=input_indig   <- C1 direct
  me5_ch_pseudo    : mE5-large, ch index, query=pseudo_input_ch  <- control (pivot, same model)
  mbert_indig      : mBERT mean-pool, indig index, query=input_indig <- C1 direct
  mbert_ch_pseudo  : mBERT mean-pool, ch index, query=pseudo_input_ch <- control (pivot, same model)
  bgem3_indig      : BGE-M3, indig index, query=input_indig       <- BGE-M3 applied directly (no pivot)

Usage: uv run python c1_b2_dense.py [setting_name ...]  (runs all if none given)
Each setting is written to results/c1_b2_dense.json as soon as it finishes.
"""
import sys
import os
import json
import numpy as np
import torch
import retrieval_common as rc

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "c1_b2_dense.json")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# (name, model_id, field, query_field, kind)
# kind: st=use SentenceTransformer directly; e5=add query/passage prefix; mbert=build mean-pool manually
SETTINGS = {
    "bgem3_ch_pseudo": ("BAAI/bge-m3", "ch", "pseudo_input_ch", "st"),
    "labse_indig":     ("sentence-transformers/LaBSE", "indig", "input_indig", "st"),
    "labse_ch_pseudo": ("sentence-transformers/LaBSE", "ch", "pseudo_input_ch", "st"),
    "me5_indig":       ("intfloat/multilingual-e5-large", "indig", "input_indig", "e5"),
    "me5_ch_pseudo":   ("intfloat/multilingual-e5-large", "ch", "pseudo_input_ch", "e5"),
    "mbert_indig":     ("bert-base-multilingual-cased", "indig", "input_indig", "mbert"),
    "mbert_ch_pseudo": ("bert-base-multilingual-cased", "ch", "pseudo_input_ch", "mbert"),
    "bgem3_indig":     ("BAAI/bge-m3", "indig", "input_indig", "st"),
}


def load_model(model_id, kind):
    from sentence_transformers import SentenceTransformer, models
    if kind == "mbert":
        word = models.Transformer(model_id, max_seq_length=128)
        pool = models.Pooling(word.get_word_embedding_dimension(), pooling_mode_mean_tokens=True)
        return SentenceTransformer(modules=[word, pool], device=DEVICE)
    return SentenceTransformer(model_id, device=DEVICE)


def encode(model, texts, kind, is_query):
    if kind == "e5":
        prefix = "query: " if is_query else "passage: "
        texts = [prefix + t for t in texts]
    emb = model.encode(texts, batch_size=64, convert_to_numpy=True,
                       normalize_embeddings=True, show_progress_bar=False)
    return emb


def run_setting(name, model):
    model_id, field, qfield, kind = SETTINGS[name]
    out = {}
    agg = {k: 0.0 for k in ["R@1", "R@5", "R@10", "R@30", "MRR", "found_rate"]}
    for lang in rc.LANGS:
        utt, next_map = rc.load_corpus(lang)
        test = rc.load_test(lang)
        corpus_emb = encode(model, [u[field] for u in utt], kind, is_query=False)
        q_emb = encode(model, [d[qfield] for d in test], kind, is_query=True)
        sims = q_emb @ corpus_emb.T  # (n_test, n_corpus), already normalized -> cosine
        recall = {k: 0 for k in rc.K_LIST}
        rr_sum, found = 0.0, 0
        for qi, d in enumerate(test):
            ranked = np.argsort(-sims[qi]).tolist()
            r = rc.gt_first_rank(ranked, next_map, d["output_indig"], d["output_ch"])
            if r is not None:
                found += 1
                rr_sum += 1.0 / (r + 1)
                for k in rc.K_LIST:
                    if r + 1 <= k:
                        recall[k] += 1
        n = len(test)
        res = {"n": n, "found_rate": round(found / n, 4), "MRR": round(rr_sum / n, 4),
               **{f"R@{k}": round(recall[k] / n, 4) for k in rc.K_LIST}}
        out[lang] = res
        for k in agg:
            agg[k] += res[k]
        print(f"  {lang:<5} R@1={res['R@1']:.2f} R@5={res['R@5']:.2f} "
              f"R@10={res['R@10']:.2f} R@30={res['R@30']:.2f} MRR={res['MRR']:.3f}")
    out["_avg"] = {k: round(v / len(rc.LANGS), 4) for k, v in agg.items()}
    a = out["_avg"]
    print(f"  AVG   R@1={a['R@1']:.2f} R@5={a['R@5']:.2f} "
          f"R@10={a['R@10']:.2f} R@30={a['R@30']:.2f} MRR={a['MRR']:.3f}")
    return out


def main():
    wanted = sys.argv[1:] or list(SETTINGS.keys())
    results = {}
    if os.path.exists(OUT):
        results = json.load(open(OUT, encoding="utf-8"))
    # group by model to avoid reloading
    by_model = {}
    for name in wanted:
        by_model.setdefault(SETTINGS[name][0], []).append(name)
    for model_id, names in by_model.items():
        print(f"\n### loading {model_id} ...")
        model = load_model(model_id, SETTINGS[names[0]][3])
        for name in names:
            print(f"# {name}")
            results[name] = run_setting(name, model)
            json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        del model
        torch.cuda.empty_cache()
    print(f"\nsaved -> {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
