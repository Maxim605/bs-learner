"""Полный эмпирический конвейер выявления межгрупповых лексических маркеров.

Структура команд:
  prepare  -- подготовить корпуса (natural only, авторство, балансировка, возрастные квартили)
  train    -- дообучить LoRA трёх моделей на трёх независимых корпусах (A, B, control)
  score    -- подсчитать PLL-word-l2r для A/B/control над отложенными текстами
  calibrate -- взять валидацию, получить порог |D| на валидационном нуле
  markers  -- из тестового разметки выбрать кандидатов, нужно d_thr из calibrate
  theory   -- проверка кандидатов по категориям Pennebaker/Newman
  imitation -- парное сравнение естественного и имитационного текста одного автора

Примеры по шагам (гендерный эксперимент A):
  python run_author_experiments.py prepare --scenario gender
  python run_author_experiments.py train --scenario gender
  python run_author_experiments.py score --scenario gender --split valid
  python run_author_experiments.py calibrate --scenario gender
  python run_author_experiments.py score --scenario gender --split test
  python run_author_experiments.py markers --scenario gender --pole_a female --pole_b male
  python run_author_experiments.py theory --markers markers_gender.csv --background bg_gender.json \
      --trait gender --side female
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from theory_lexicons import CATEGORIES

from prepare_author_profiling import (
    SCENARIOS,
    build_age,
    build_age_extreme,
    build_gender,
    prepare_corpus,
)

POLES = {
    "gender": ("female", "male", "control"),
    "age": ("young", "old", "control"),
    "age_imitation": ("younger", "older", "natural"),
    "gender_imitation": ("as_female", "as_male", "natural"),
}


def _prepared_path(prepared, scenario, pole):
    return Path(prepared) / scenario / pole


def _train_command(python, train_file, valid_file, output, args):
    return [
        python, "-u", "train_lora.py",
        "--base_model", args.base,
        "--train_file", str(train_file),
        "--valid_file", str(valid_file),
        "--output_dir", str(output),
        "--epochs", str(args.epochs),
        "--patience", str(args.patience),
        "--batch_size", str(args.batch_size),
        "--grad_accum", str(args.grad_accum),
        "--lr", str(args.lr),
        "--rank", str(args.rank),
        "--alpha", str(args.alpha),
        "--max_len", str(args.max_len),
        "--seed", str(args.seed),
    ]


def prepare(args):
    input_dir = Path(args.input_dir)
    out_dir = Path(args.prepared)
    if args.reprepare or not (out_dir / "prepare_report.json").exists():
        prepare_corpus(input_dir, out_dir, args.seed)
    for scenario in args.scenarios:
        report = json.loads((out_dir / scenario / "prepare_report.json").read_text(encoding="utf-8"))
        print(json.dumps(report, ensure_ascii=False), flush=True)


def _by_ids(records, ids):
    by_id = {str(r["id"]): r for r in records}
    out = []
    for i in ids:
        if i not in by_id:
            raise SystemExit(f"нет записи {i} в исходном jsonl")
        r = dict(by_id[i])
        r["group"] = None
        out.append(r)
    return out


def build_input_jsonl(input_dir, prepared, scenario, split, out_path, limit=0):
    """Собирает jsonl для подсчёта: по каждому полюсу одна запись с текстом из него
    и группой=имя_полюса. Всё в один файл (записи пронумерованы не нужны).
    """
    prepared = Path(prepared)
    split_dir = prepared / scenario
    records = []
    with open(Path(input_dir) / f"{split}.jsonl", encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    by_id = {str(r["id"]): r for r in rows}
    for _pole in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        p = _pole
        meta = json.loads((p / split / "meta.json").read_text(encoding="utf-8"))
        ids = meta["ids"]
        if limit:
            ids = ids[:limit]
        for i in ids:
            if i not in by_id:
                raise SystemExit(f"нет записи {i} в {input_dir}/{split}.jsonl")
            r = dict(by_id[i])
            r["group"] = p.name
            r["kind"] = "natural"
            records.append(r)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8-sig") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"input {len(records)} -> {out_path}", flush=True)


def train(args):
    python = sys.executable
    for scenario in args.scenarios:
        for pole in POLES[scenario]:
            prepared = _prepared_path(args.prepared, scenario, pole)
            output = Path(args.models_dir) / scenario / pole
            report = output / "train_report.json"
            if report.exists() and not args.retrain:
                print(f"уже обучено {scenario}/{pole}", flush=True)
                continue
            if not (prepared / "train" / "texts.txt").exists():
                raise SystemExit(f"нет обучающих текстов: {prepared}")
            command = _train_command(python, prepared / "train" / "texts.txt",
                                     prepared / "valid" / "texts.txt", output, args)
            print(" ".join(command), flush=True)
            progress = output / "progress.json"
            last_step = -1
            stalls = 0
            startups = 0
            for attempt in range(1, 41):
                time.sleep(8)
                result = subprocess.run(command)
                if result.returncode == 0:
                    return
                step = -1
                if progress.exists():
                    step = json.loads(progress.read_text(encoding="utf-8")).get("done_steps", -1)
                print(f"{scenario}/{pole}: обрыв {attempt}, код {result.returncode}, шаг {step}", flush=True)
                time.sleep(20)
                if step < 0:
                    startups += 1
                    if startups >= 8 or result.returncode not in (1, 2, 3221226505):
                        raise SystemExit(f"не удалось обучить {scenario}/{pole}")
                    print(f"{scenario}/{pole}: устройство не ответило, повтор", flush=True)
                    continue
                if result.returncode != 2 or step <= last_step:
                    stalls += 1
                    if stalls >= 3 or result.returncode not in (2, 3221226505):
                        raise SystemExit(f"не удалось обучить {scenario}/{pole}")
                else:
                    stalls = 0
                    last_step = step


def _load_models_arg(value):
    """Принимает либо JSON-строку "a": path, либо путь до json-файла."""
    if not value:
        return {}
    if os.path.isfile(value):
        with open(value, encoding="utf-8") as f:
            return json.load(f)
    return json.loads(value)


def score(args):
    input_dir = Path(args.input)
    model_map = _load_models_arg(args.models)
    if set(model_map) != set(POLES[args.scenario]):
        raise SystemExit(f"модели должны быть {POLES[args.scenario]}")
    input_path = input_dir / f"{args.scenario}_{args.split}.jsonl"
    build_input_jsonl(input_dir, args.prepared, args.scenario, args.split, input_path,
                      limit=getattr(args, "limit", 0))
    out_path = Path(args.out)
    command = [
        sys.executable, "-u", "author_score.py",
        "--input", str(input_path),
        "--models", str(args.models),
        "--base_model", args.base,
        "--out", str(out_path),
        "--batch_size", str(args.batch_size),
        "--max_len", str(args.max_len),
        "--scheme", args.scheme,
        "--stride", str(args.stride),
        "--device", args.device,
    ]
    print(" ".join(command), flush=True)
    result = subprocess.run(command)
    if result.returncode != 0:
        raise SystemExit(f"score упал {args.scenario}/{args.split}")


def calibrate(args):
    validated = Path(args.validated)
    build_input_jsonl(args.input, args.prepared, args.scenario, args.split,
                      validated / f"{args.scenario}_{args.split}.jsonl",
                      limit=getattr(args, "limit", 0))
    model_map = _load_models_arg(args.models)
    command = [
        sys.executable, "-u", "author_score.py",
        "--input", str(validated / f"{args.scenario}_valid.jsonl"),
        "--models", str(model_map),
        "--base_model", args.base,
        "--out", str(validated / f"{args.scenario}_valid_scored.jsonl"),
        "--batch_size", str(args.batch_size),
        "--max_len", str(args.max_len),
        "--scheme", args.scheme,
        "--device", args.device,
    ]
    print(" ".join(command), flush=True)
    result = subprocess.run(command)
    if result.returncode != 0:
        raise SystemExit(f"валидационный score упал {args.scenario}")
    print("валидация расчитана", flush=True)


def markers(args):
    input_path = Path(args.input)
    if not input_path.exists():
        input_path = Path(args.prepared) / args.scenario / args.split / "scored.jsonl"
    command = [
        sys.executable, "-u", "author_markers.py",
        "--input", str(input_path),
        "--validation", str(args.validation),
        "--out", str(args.out),
        "--background", str(args.background),
        "--pole_a", args.pole_a,
        "--pole_b", args.pole_b,
        "--alpha", str(args.alpha),
        "--n_perm", str(args.n_perm),
        "--min_authors", str(args.min_authors),
        "--seed", str(args.seed),
    ]
    print(" ".join(command), flush=True)
    result = subprocess.run(command)
    if result.returncode != 0:
        raise SystemExit(f"markers упали {args.scenario}")
    meta = json.loads(Path(args.out.replace(".csv", ".json")).read_text(encoding="utf-8"))
    print(json.dumps(meta, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description="Конвейер трёх MLM для лексических маркеров")
    ap.add_argument("--input_dir", default="data/author_profiling")
    ap.add_argument("--prepared", default="data/author_profiling/prepared")
    ap.add_argument("--models_dir", default="models/lora")
    ap.add_argument("--base", default="DeepPavlov/rubert-base-cased")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    ap.add_argument("--retrain", action="store_true")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--input_dir", default="data/author_profiling")
    p.add_argument("--prepared", default="data/author_profiling/prepared")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scenarios", nargs="*", default=None)
    p.add_argument("--reprepare", action="store_true")

    p = sub.add_parser("train")
    p.add_argument("--prepared", default="data/author_profiling/prepared")
    p.add_argument("--models_dir", default="models/lora")
    p.add_argument("--base", default="DeepPavlov/rubert-base-cased")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--patience", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=int, default=16)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scenarios", nargs="*", default=None)
    p.add_argument("--retrain", action="store_true")

    p = sub.add_parser("score")
    p.add_argument("--prepared", default="data/author_profiling/prepared")
    p.add_argument("--input", default="data/author_profiling")
    p.add_argument("--models", required=True, help="json: pole_a->path pole_b->path control->path")
    p.add_argument("--base", default="DeepPavlov/rubert-base-cased")
    p.add_argument("--scenario", required=True)
    p.add_argument("--split", required=True, choices=("valid", "test"))
    p.add_argument("--out", required=True)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--scheme", choices=("l2r", "word", "stride"), default="l2r")
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--device", choices=("xpu", "cpu"), default=None)
    p.add_argument("--limit", type=int, default=0,
                   help="пилот: не более N текстов на полюс (0 = все)")

    p = sub.add_parser("calibrate")
    p.add_argument("--prepared", default="data/author_profiling/prepared")
    p.add_argument("--input", default="data/author_profiling")
    p.add_argument("--models", required=True, help="json: pole_a->path pole_b->path control->path")
    p.add_argument("--base", default="DeepPavlov/rubert-base-cased")
    p.add_argument("--scenario", required=True, choices=("gender", "age"))
    p.add_argument("--validated", default="data/author_profiling/calibrated")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--scheme", choices=("l2r", "word", "stride"), default="l2r")
    p.add_argument("--device", choices=("xpu", "cpu"), default=None)
    p.add_argument("--limit", type=int, default=0)

    p = sub.add_parser("markers")
    p.add_argument("--prepared", default="data/author_profiling/prepared")
    p.add_argument("--input", default=None, help="предварительно расчётанный scored jsonl")
    p.add_argument("--validation", required=True, help="scored валидации для порога d_thr")
    p.add_argument("--out", required=True)
    p.add_argument("--background", required=True, help="файл частот основ для theory")
    p.add_argument("--pole_a", required=True)
    p.add_argument("--pole_b", required=True)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--n_perm", type=int, default=500)
    p.add_argument("--min_authors", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scenario", required=True)

    p = sub.add_parser("theory")
    p.add_argument("--prepared", default="data/author_profiling/prepared")
    p.add_argument("--markers", required=True, help="markers csv из stage markers")
    p.add_argument("--background", required=True, help="background json из stage markers")
    p.add_argument("--trait", required=True, choices=sorted(CATEGORIES))
    p.add_argument("--side", required=True, choices=(
        "female", "male", "young", "old"))
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--alpha", type=float, default=0.05)

    p = sub.add_parser("imitation")
    p.add_argument("--input", required=True)
    p.add_argument("--models", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--trait", choices=("gender", "age"))
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--scheme", choices=("l2r", "word", "stride"), default="l2r")

    args = ap.parse_args()
    globals()[args.command](args)


if __name__ == "__main__":
    main()
