"""Доменный MLM по фолдам: каждое эссе оценивает модель, которая его не видела.

Одна модель на всех эссе помнит их текст, и log P для своих эссе — память, а не
групповая норма задания. Здесь эссе делятся на k фолдов, LoRA фолда учится на
остальных (train_lora.py, Arc, fp32). Ранняя остановка смотрит на два эссе из
обучающей части, а не на эссе, которые фолд потом оценивает. Шапка, заголовки
и подпись в обучение не идут (essay_text.body_text).

    python train_domain_oof.py --essays data/essays.jsonl --out models/mlm_essay_oof --folds 4
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys

from essay_text import body_text


def assign_folds(ids, k, seed=42):
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    return {eid: n % k for n, eid in enumerate(ids)}


def write_docs(path, texts):
    with open(path, "w", encoding="utf-8") as f:
        for text in texts:
            f.write(" ".join(body_text(text).split()) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--essays", default="data/essays.jsonl")
    ap.add_argument("--base_model", default="DeepPavlov/rubert-base-cased")
    ap.add_argument("--out", default="models/mlm_essay_oof")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--n_val", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--retrain", action="store_true")
    args = ap.parse_args()

    essays = {}
    with open(args.essays, encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                essays[str(r["id"])] = r["text"]
    folds = assign_folds(essays, args.folds, args.seed)
    os.makedirs(args.out, exist_ok=True)
    reports, val_ids = {}, {}
    for k in range(args.folds):
        model_dir = os.path.join(args.out, f"fold{k}")
        rest = sorted(e for e in essays if folds[e] != k)
        random.Random(args.seed + k).shuffle(rest)
        val, train = rest[:args.n_val], rest[args.n_val:]
        val_ids[k] = val
        train_file = os.path.join(args.out, f"fold{k}_train.txt")
        valid_file = os.path.join(args.out, f"fold{k}_valid.txt")
        write_docs(train_file, [essays[e] for e in train])
        write_docs(valid_file, [essays[e] for e in val])
        if args.retrain and os.path.isdir(model_dir):
            shutil.rmtree(model_dir)
        for attempt in range(15):
            if os.path.exists(os.path.join(model_dir, "train_report.json")):
                break
            if attempt:
                print(f"fold{k}: повтор {attempt} после обрыва XPU", flush=True)
            done = subprocess.run([
                sys.executable, "train_lora.py", "--base_model", args.base_model,
                "--train_file", train_file, "--valid_file", valid_file, "--output_dir", model_dir,
                "--epochs", str(args.epochs), "--patience", str(args.patience),
                "--max_len", str(args.max_len), "--lr", str(args.lr), "--rank", str(args.rank),
                "--alpha", str(2 * args.rank), "--seed", str(args.seed),
                "--batch_size", "2", "--grad_accum", "4", "--val_repeats", "16",
            ])
            if done.returncode == 0:
                break
        with open(os.path.join(model_dir, "train_report.json"), encoding="utf-8") as f:
            reports[k] = json.load(f)
    with open(os.path.join(args.out, "folds.json"), "w", encoding="utf-8") as f:
        json.dump({"folds": folds, "valid": val_ids, "reports": reports}, f, ensure_ascii=False, indent=2)
    for k, r in reports.items():
        print(f"fold{k}: docs={r['docs']} blocks={r['blocks']} "
              f"val_loss {r['val_loss_before']:.3f} -> {r['val_loss_after']:.3f} best_epoch={r['best_epoch']}")


if __name__ == "__main__":
    main()
