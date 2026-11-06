"""Одинаковый прогон MLM для высокой и низкой группы одной черты.

Обе модели получают один seed, одну базу, один max_len, один learning rate
и один объём эпох. max_len берётся по более короткой группе, чтобы короткая
не ужала длину блока в одиночку. На CPU эффективный батч 16 собирается из
батча 4 и накопления градиента: полный батч 16 на RuBERT в память не лезет.

    python run_traits.py --input data/ruspersonality.jsonl --traits extraversion
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from model_io import load_tokenizer
from prepare_traits import WORD_RE, load_table, run_prepare
from train_mlm import make_blocks, read_docs

ROOT = Path(__file__).resolve().parent


def _words(path):
    if not path.exists():
        return 0
    return len(WORD_RE.findall(path.read_text(encoding="utf-8")))


def _aligned_maxlen(high, low, tokenizer, requested):
    docs_h = read_docs(high, 0, 42) if high.exists() else []
    docs_l = read_docs(low, 0, 42) if low.exists() else []
    if not docs_h or not docs_l:
        return requested
    _, len_h = make_blocks(docs_h, tokenizer, requested)
    _, len_l = make_blocks(docs_l, tokenizer, requested)
    return min(len_h, len_l)


def _run(cmd):
    print(" ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def train_pair(trait_dir, models_dir, base, epochs, patience, seed, batch, accum, maxlen, lr, freeze, retrain):
    high_txt = trait_dir / "train_high.txt"
    low_txt = trait_dir / "train_low.txt"
    if _words(high_txt) == 0 or _words(low_txt) == 0:
        print(f"{trait_dir.name}: пустой train, обучение пропущено")
        return None
    n_words = min(_words(high_txt), _words(low_txt))
    tokens = int(n_words * 1.4)
    used_lr = lr if lr is not None else (2e-5 if tokens < 100_000 else 5e-5)
    used_freeze = freeze if freeze is not None else (8 if n_words < 8000 else 0)
    tokenizer = load_tokenizer(base)
    used_len = _aligned_maxlen(high_txt, low_txt, tokenizer, maxlen)
    paths = {}
    for side, src in (("high", high_txt), ("low", low_txt)):
        out = models_dir / f"mlm_{trait_dir.name}_{side}"
        paths[side] = out
        if (out / "train_report.json").exists() and not retrain:
            print(f"{out.name}: уже обучена, пропуск (см. --retrain)")
            continue
        _run([
            sys.executable, str(ROOT / "train_mlm.py"),
            "--base_model", base,
            "--train_file", str(src),
            "--output_dir", str(out),
            "--max_len", str(used_len),
            "--epochs", str(epochs),
            "--patience", str(patience),
            "--lr", f"{used_lr:g}",
            "--batch_size", str(batch),
            "--grad_accum", str(accum),
            "--freeze_bottom", str(used_freeze),
            "--seed", str(seed),
            "--wwm",
        ])
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="jsonl или csv RusPersonality; не нужен, если --skip_prepare")
    ap.add_argument("--texts_dir")
    ap.add_argument("--out_dir", default="data/traits")
    ap.add_argument("--models_dir", default="models")
    ap.add_argument("--base", default="DeepPavlov/rubert-base-cased")
    ap.add_argument("--traits", help="через запятую")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--freeze_bottom", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scheme", choices=("l2r", "word", "stride"), default="l2r")
    ap.add_argument("--batch_size", type=int, default=0, help="0 = 4 на CPU и 16 на GPU")
    ap.add_argument("--quantile", type=float, default=0.25)
    ap.add_argument("--min_authors", type=int, default=12)
    ap.add_argument("--min_words", type=int, default=30)
    ap.add_argument("--marker_authors", type=int, default=3)
    ap.add_argument("--reprepare", action="store_true")
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--skip_prepare", action="store_true")
    ap.add_argument("--skip_train", action="store_true")
    ap.add_argument("--quantize", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    out_dir = Path(args.out_dir)
    if not args.skip_prepare:
        if not args.input:
            raise SystemExit(
                "нужен --input с текстами и баллами Большой пятёрки. "
                "RusPersonality в репозиторий не входит, его присылают по запросу "
                "на centr_rus_yaz@mail.ru (база RusIdiolect)."
            )
        if args.reprepare or not (out_dir / "prepare_report.json").exists():
            traits = [t.strip() for t in args.traits.split(",")] if args.traits else None
            run_prepare(
                load_table(args.input, args.texts_dir), out_dir, traits,
                args.seed, args.quantile, args.min_authors, args.min_words,
            )
    if not out_dir.exists():
        raise SystemExit(f"нет каталога {out_dir}")
    wanted = {t.strip() for t in args.traits.split(",")} if args.traits else None
    trait_dirs = [p for p in sorted(out_dir.iterdir()) if p.is_dir() and (not wanted or p.name in wanted)]
    if not trait_dirs:
        raise SystemExit(f"в {out_dir} нет подвыборок черт")

    if torch.cuda.is_available():
        batch = args.batch_size or 16
        accum = 1
    else:
        batch = args.batch_size or 4
        accum = 4 if batch <= 4 else 1
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    for trait_dir in trait_dirs:
        print(f"\n=== {trait_dir.name} ===", flush=True)
        paths = None
        if not args.skip_train:
            paths = train_pair(
                trait_dir, models_dir, args.base, args.epochs, args.patience, args.seed,
                batch, accum, args.max_len, args.lr, args.freeze_bottom, args.retrain,
            )
        high = models_dir / f"mlm_{trait_dir.name}_high"
        low = models_dir / f"mlm_{trait_dir.name}_low"
        if paths is None and not ((high / "train_report.json").exists() and (low / "train_report.json").exists()):
            if args.skip_train:
                print("моделей ещё нет")
            continue
        discover = trait_dir / "discover.jsonl"
        confirm = trait_dir / "confirm.jsonl"
        if not discover.exists() or discover.stat().st_size == 0:
            print("discover пуст: маркеры по обучающим текстам не считаю, модель просто запомнит их слова")
            continue
        markers_path = trait_dir / "markers.csv"
        cmd = [
            sys.executable, str(ROOT / "markers.py"),
            "--high", str(high), "--low", str(low),
            "--input", str(discover), "--out", str(markers_path),
            "--scheme", args.scheme, "--min_authors", str(args.marker_authors),
            "--batch_size", "16",
        ]
        if args.quantize:
            cmd.append("--quantize")
        _run(cmd)
        if confirm.exists() and confirm.stat().st_size:
            _run([
                sys.executable, str(ROOT / "validate_markers.py"),
                "--markers", str(markers_path), "--confirm", str(confirm),
                "--out", str(trait_dir / "validation.json"),
            ])
        else:
            print("confirm пуст: частотную проверку на отложенных авторах сделать нельзя")
    print("\nготово. Маркеры лежат в data/traits/<черта>/markers.csv, проверка — в validation.json.")


if __name__ == "__main__":
    main()
