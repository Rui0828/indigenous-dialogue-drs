"""
R2-2 (translation side) — training-based translation baseline (LoRA).

Parameter-efficient fine-tune (LoRA) of mT5-base on the in-language parallel
dialogue pairs (indig -> Chinese, about 2,000 pairs per language), then translate
the D_eval inputs and score chrF++ / BLEU against input_ch. This is the
training-based counterpart to our training-free on-the-fly translation, and the
direct comparison shows whether a trained MT model is viable under this scarcity.

LoRA + bf16, with a held-out validation split and early stopping. $0 (local GPU).
Data paths follow retrieval_common (DRS_CORPUS_DIR / DRS_DEVAL_DIR); the
klokah-derived corpus is not bundled, rebuild it via reconstruct/ first.
Usage: python3 -u c3_mt_translation.py [CAA DDS ...]
"""
import os
import sys
import json
import time
import random
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import LoraConfig, get_peft_model, TaskType
from sacrebleu.metrics import CHRF, BLEU
import retrieval_common as rc

B1_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "b1_translation_quality.json")
OUT = os.environ.get("DRS_C3_OUT", os.path.join(os.path.dirname(__file__), "..", "results", "c3_mt_translation.json"))
MODEL = "google/mt5-base"
PREFIX = "translate to Chinese: "
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS, BATCH, LR, MAXLEN, PATIENCE = 200, 16, 1e-3, 96, 10

chrf = CHRF(word_order=2)
bleu = BLEU(tokenize="zh", effective_order=True)


def fmt(s):
    s = int(s)
    return f"{s // 60}m{s % 60:02d}s"


def corpus_pairs(lang):
    dialogue = json.load(open(f"{rc.DATA_DIR}/{lang}/{lang}_dialogue.json", encoding="utf-8"))
    return [(p[0], p[1]) for sec in dialogue for p in sec if p[0].strip() and p[1].strip()]


def train_one(lang):
    print(f"\n### {lang}: loading {MODEL} + LoRA ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, use_fast=False)
    base = AutoModelForSeq2SeqLM.from_pretrained(MODEL).to(DEVICE)
    lora = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=32, lora_alpha=64,
                      lora_dropout=0.05, target_modules=["q", "k", "v", "o"])
    model = get_peft_model(base, lora)
    model.print_trainable_parameters()

    pairs = corpus_pairs(lang)
    random.seed(42)
    random.shuffle(pairs)
    n_val = max(50, len(pairs) // 10)
    val_pairs, train_pairs = pairs[:n_val], pairs[n_val:]
    print(f"  {len(pairs)} pairs -> {len(train_pairs)} train / {len(val_pairs)} val", flush=True)

    def collate(batch):
        src = [PREFIX + s for s, _ in batch]
        tgt = [t for _, t in batch]
        enc = tok(src, text_target=tgt, max_length=MAXLEN, truncation=True,
                  padding=True, return_tensors="pt")
        labels = enc["labels"].clone()
        labels[labels == tok.pad_token_id] = -100
        return enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE), labels.to(DEVICE)

    train_loader = DataLoader(train_pairs, batch_size=BATCH, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_pairs, batch_size=BATCH, shuffle=False, collate_fn=collate)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    best_val, best_state, bad, t0 = float("inf"), None, 0, time.time()
    for ep in range(EPOCHS):
        model.train()
        tr = 0.0
        for ids, mask, labels in train_loader:
            with autocast:
                out = model(input_ids=ids, attention_mask=mask, labels=labels)
            out.loss.backward()
            opt.step(); opt.zero_grad()
            tr += out.loss.item()
        model.eval()
        vl = 0.0
        with torch.no_grad():
            for ids, mask, labels in val_loader:
                with autocast:
                    vl += model(input_ids=ids, attention_mask=mask, labels=labels).loss.item()
        tr /= len(train_loader); vl /= len(val_loader)

        improved = vl < best_val - 1e-3
        if improved:
            best_val = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora" in k.lower()}
            bad = 0
        else:
            bad += 1
        el = time.time() - t0
        eta = el / (ep + 1) * (EPOCHS - ep - 1)
        ts = time.strftime("%H:%M:%S")
        print(f"[{ts}] [{lang}] {100*(ep+1)//EPOCHS:>3d}% ep{ep+1:>2d}/{EPOCHS} | "
              f"train {tr:.3f} val {vl:.3f} best {best_val:.3f} | bad {bad}/{PATIENCE} | "
              f"elapsed {fmt(el)} eta {fmt(eta)}", flush=True)
        if bad >= PATIENCE:
            print(f"[{lang}] early stop at epoch {ep+1}", flush=True)
            break
    if best_state:
        model.load_state_dict(best_state, strict=False)

    # translate D_eval inputs
    test = rc.load_test(lang)
    model.eval()
    hyps, refs = [], []
    with torch.no_grad():
        for i in range(0, len(test), BATCH):
            chunk = test[i:i + BATCH]
            src = [PREFIX + d["input_indig"] for d in chunk]
            enc = tok(src, max_length=MAXLEN, truncation=True, padding=True, return_tensors="pt").to(DEVICE)
            with autocast:
                gen = model.generate(**enc, max_new_tokens=64, num_beams=4)
            for d, o in zip(chunk, tok.batch_decode(gen, skip_special_tokens=True)):
                hyps.append(o.strip()); refs.append(d["input_ch"].strip())
            done = min(i + BATCH, len(test))
            print(f"[{lang}] translate {100*done//len(test):>3d}% | {done}/{len(test)}", flush=True)

    res = {
        "n": len(hyps),
        "chrF++": round(chrf.corpus_score(hyps, [refs]).score, 2),
        "BLEU": round(bleu.corpus_score(hyps, [refs]).score, 2),
        "n_train_pairs": len(train_pairs),
        "best_val_loss": round(best_val, 3),
        "sample": [{"indig": test[k]["input_indig"], "mt": hyps[k], "ref": refs[k]} for k in range(3)],
    }
    del model, base
    torch.cuda.empty_cache()
    return res


def main():
    langs = sys.argv[1:] or ["CAA", "DDS"]
    b1 = json.load(open(B1_PATH, encoding="utf-8")) if os.path.exists(B1_PATH) else {}
    results = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    for li, lang in enumerate(langs, 1):
        print(f"\n===== [{li}/{len(langs)}] {lang} =====", flush=True)
        results[lang] = train_one(lang)
        json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        ot = b1.get(lang, {})
        print(f"  [{lang}] trained-MT(LoRA) chrF++={results[lang]['chrF++']} BLEU={results[lang]['BLEU']}"
              f"  vs on-the-fly chrF++={ot.get('chrF++')} BLEU={ot.get('BLEU')}", flush=True)

    print("\n=== Training-based MT (LoRA) vs on-the-fly translation (chrF++ / BLEU) ===")
    print(f"{'Lang':<6}{'MT chrF++':>12}{'OTF chrF++':>12}{'MT BLEU':>10}{'OTF BLEU':>10}")
    for lang in langs:
        r = results.get(lang, {}); ot = b1.get(lang, {})
        print(f"{lang:<6}{r.get('chrF++'):>12}{ot.get('chrF++'):>12}{r.get('BLEU'):>10}{ot.get('BLEU'):>10}")
    print(f"\nsaved -> {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
