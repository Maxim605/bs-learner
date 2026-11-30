"""Скрипт подсчёта вероятностей для трёх MLM (A/B/control) над входным jsonl.

Входные записи: {"author_id": str, "group": pole_a или pole_b, "kind": str, "text": str}.
Для каждой записи DomainDiffScorer запускает три модели и пишет:
{"id": ..., "author_id": ..., "group": ..., "kind": ..., "text": ..., "words": [...]}
каждая лексема имеет lp: {pole_a: logP, pole_b: logP, control: logP} (среднее по
подтокенам, PLL-word-l2r), n_sub, odd.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Без этих флагов Level Zero на Arc 140T портится очередь на десятки шагов,
# хотя loss в fp32 и так нормальный; значит, FPGA-очередь на XPU.
os.environ["UR_L0_USE_IMMEDIATE_COMMANDLISTS"] = "1"
os.environ["SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS"] = "1"

import torch  # noqa: E402

from model_io import load_tokenizer  # noqa: E402
from scoring import DomainDiffScorer  # noqa: E402


def xpu_device():
    if not hasattr(torch, "xpu") or not torch.xpu.is_available():
        return torch.device("cpu")
    torch.xpu.set_device(0)
    return torch.device("xpu")


def load_scorer(base_model, domains, device, batch_size, max_len, scheme, stride):
    tokenizer = load_tokenizer(base_model)
    if not tokenizer.is_fast:
        raise SystemExit("нужен быстрый токенизатор (offsets и word_ids)")
    return DomainDiffScorer(
        base_model, domains,
        device=device, batch_size=batch_size, max_len=max_len,
        scheme=scheme, stride=stride, load_base=False,
    )


def _load_models_arg(value):
    """Принимает JSON-строку или путь до json-файла со списком моделей."""
    if not value:
        return {}
    if os.path.isfile(value):
        with open(value, encoding="utf-8") as f:
            return json.load(f)
    return json.loads(value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="jsonl сырых записей")
    ap.add_argument("--models", required=True, help="json: \"pole_a\": path, \"pole_b\": path, \"control\": path")
    ap.add_argument("--base_model", default="DeepPavlov/rubert-base-cased")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--scheme", choices=("l2r", "word", "stride"), default="l2r")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--device", choices=("xpu", "cpu"), default=None)
    args = ap.parse_args()

    models = _load_models_arg(args.models)
    if len(models) != 3:
        raise SystemExit("--models должен содержать ровно три адаптера (A, B, control)")
    device = xpu_device() if args.device == "xpu" else torch.device("cpu")
    scorer = load_scorer(args.base_model, models, device, args.batch_size,
                        args.max_len, args.scheme, args.stride)
    print(f"модели: {', '.join(models)} -> {device}", flush=True)

    records = []
    with open(args.input, encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    print(f"записей {len(records)}", flush=True)

    written = 0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8-sig") as f:
        for rec, item in zip(records, scorer.score_text_batch(records)):
            row = dict(rec)
            row["text"] = item["text"]
            row["words"] = item["words"]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
            if written % 20 == 0 or written == len(records):
                print(f" scored {written}/{len(records)}", flush=True)
    print(f"готово: {out_path}", flush=True)


if __name__ == "__main__":
    main()
