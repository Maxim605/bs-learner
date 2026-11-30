"""Готовит три сценария author_profiling и обучает LoRA каждого полюса и контроля.

Девять адаптеров: age/{young,old,control}, age_imitation/{younger,older,natural},
gender_imitation/{as_female,as_male,natural}. Одинаковые база, rank, seed и длина блока.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from prepare_author_profiling import SCENARIOS, prepare_corpus

POLES = {
    "gender": ("female", "male", "control"),
    "age": ("young", "old", "control"),
    "age_imitation": ("younger", "older", "natural"),
    "gender_imitation": ("as_female", "as_male", "natural"),
}


def train_one(python, args, scenario, pole):
    prepared = Path(args.prepared) / scenario / pole
    train_file = prepared / "train" / "texts.txt"
    valid_file = prepared / "valid" / "texts.txt"
    output = Path(args.models_dir) / scenario / pole
    report = output / "train_report.json"
    if report.exists() and not args.retrain:
        print(f"уже обучено {scenario}/{pole}", flush=True)
        return
    if not train_file.exists() or train_file.stat().st_size == 0:
        raise SystemExit(f"нет обучающих текстов: {train_file}")
    command = [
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
    print(" ".join(command), flush=True)
    progress = output / "progress.json"
    last_step = -1
    stalls = 0
    startups = 0
    for attempt in range(1, 41):
        # Предыдущий процесс Arc отпускает очередь Level Zero не сразу.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", default="data/author_profiling")
    ap.add_argument("--prepared", default="data/author_profiling/prepared")
    ap.add_argument("--models_dir", default="models/lora")
    ap.add_argument("--base", default="DeepPavlov/rubert-base-cased")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    ap.add_argument("--skip_prepare", action="store_true")
    ap.add_argument("--reprepare", action="store_true")
    ap.add_argument("--retrain", action="store_true")
    args = ap.parse_args()
    report_path = Path(args.prepared) / "prepare_report.json"
    if not args.skip_prepare and (args.reprepare or not report_path.exists()):
        prepare_corpus(args.input_dir, args.prepared, args.seed)
    python = sys.executable
    for scenario in args.scenarios:
        for pole in POLES[scenario]:
            train_one(python, args, scenario, pole)


if __name__ == "__main__":
    main()
