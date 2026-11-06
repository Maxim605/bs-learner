"""Маркеры черты: сравнение MLM высокой и низкой группы.

Для слова берётся средний log P по подтокенам. z считается по всему
набору текстов сразу (медиана и MAD), а не внутри одного короткого эссе:
на эссе из нескольких слов выброс раздувает СКО и перестаёт быть выбросом.

Маркер высокого полюса — слово, которое модель High считает ожидаемым,
а модель Low нет: z_high >= порога и z_low <= -порога. Обратное — маркер
низкого полюса. Рядом пишется z разности log P, по ней же строится рейтинг,
если строгих маркеров мало.

Считать маркеры нужно на текстах, которых не было в дообучении.
"""
import argparse
import csv
import json
import os
import statistics
from collections import Counter, defaultdict

import torch

from lexicon import DEFAULT_IGNORE, IgnoreList, stem_ru
from scoring import DomainDiffScorer, robust_center_scale


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _z(value, center, scale):
    return (value - center) / (scale or 1.0)


def extract_markers(scorer, records, z_thr=2.0, min_authors=3, ignore=None, calibrate=None):
    ignore = ignore or IgnoreList(DEFAULT_IGNORE)
    sources = [("input", records)]
    if calibrate:
        sources.append(("calibrate", calibrate))
    bank = {}
    n_done, n_all = 0, sum(len(rows) for _, rows in sources)
    for kind, rows in sources:
        for rec in rows:
            n_done += 1
            item = scorer.score_text(rec["text"], rec.get("author_id"))
            item["author_id"] = str(rec.get("author_id"))
            item["group"] = rec.get("group", "")
            item["kind"] = kind
            bank.setdefault(kind, []).append(item)
            if n_done == 1 or n_done % 5 == 0 or n_done == n_all:
                print(f"вероятности {n_done}/{n_all}", flush=True)
    ref = bank.get("calibrate") or bank.get("input") or []
    values = {"high": [], "low": [], "delta": []}
    for item in ref:
        for w in item["words"]:
            if not w["is_word"] or w["text"] in ignore or not w.get("n_sub"):
                continue
            if "high" not in w["lp"] or "low" not in w["lp"]:
                continue
            values["high"].append(w["lp"]["high"])
            values["low"].append(w["lp"]["low"])
            values["delta"].append(w["lp"]["high"] - w["lp"]["low"])
    stats = {name: robust_center_scale(vals) for name, vals in values.items()}

    per_stem = defaultdict(lambda: defaultdict(lambda: {
        "zh": [], "zl": [], "zd": [], "d": [], "forms": Counter(), "group": None,
    }))
    for item in bank.get("input", []):
        author = item["author_id"]
        for w in item["words"]:
            if not w["is_word"] or w["text"] in ignore or not w.get("n_sub"):
                continue
            if "high" not in w["lp"] or "low" not in w["lp"]:
                continue
            delta = w["lp"]["high"] - w["lp"]["low"]
            zh = _z(w["lp"]["high"], *stats["high"])
            zl = _z(w["lp"]["low"], *stats["low"])
            zd = _z(delta, *stats["delta"])
            slot = per_stem[stem_ru(w["text"])][author]
            slot["zh"].append(zh)
            slot["zl"].append(zl)
            slot["zd"].append(zd)
            slot["d"].append(delta)
            slot["forms"][w["text"].lower()] += 1
            slot["group"] = item["group"]

    rows = []
    for stem, authors in per_stem.items():
        if not stem or len(authors) < min_authors:
            continue
        mean_zh = statistics.fmean(statistics.fmean(a["zh"]) for a in authors.values())
        mean_zl = statistics.fmean(statistics.fmean(a["zl"]) for a in authors.values())
        mean_zd = statistics.fmean(statistics.fmean(a["zd"]) for a in authors.values())
        mean_d = statistics.fmean(statistics.fmean(a["d"]) for a in authors.values())
        forms = Counter()
        n_tokens = 0
        disc_high = disc_low = 0
        for a in authors.values():
            forms.update(a["forms"])
            n_tokens += sum(a["forms"].values())
            disc_high += a["group"] == "high"
            disc_low += a["group"] == "low"
        if mean_zh >= z_thr and mean_zl <= -z_thr:
            side = "high"
        elif mean_zl >= z_thr and mean_zh <= -z_thr:
            side = "low"
        else:
            side = ""
        rows.append({
            "stem": stem,
            "side": side,
            "n_authors": len(authors),
            "n_tokens": n_tokens,
            "mean_z_high": mean_zh,
            "mean_z_low": mean_zl,
            "mean_delta": mean_d,
            "mean_z_delta": mean_zd,
            "disc_high": disc_high,
            "disc_low": disc_low,
            "forms": "|".join(w for w, _ in forms.most_common(5)),
        })
    rows.sort(key=lambda r: -r["mean_z_delta"])
    return rows, stats


def write_markers(rows, path):
    fields = ["stem", "side", "n_authors", "n_tokens", "mean_z_high", "mean_z_low",
              "mean_delta", "mean_z_delta", "disc_high", "disc_low", "forms"]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, delimiter=";")
        wr.writeheader()
        for row in rows:
            out = dict(row)
            for key in ("mean_z_high", "mean_z_low", "mean_delta", "mean_z_delta"):
                out[key] = f"{row[key]:.4f}"
            wr.writerow(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--high", required=True, help="модель, дообученная на высоком полюсе")
    ap.add_argument("--low", required=True)
    ap.add_argument("--input", required=True, help="jsonl текстов, не входивших в обучение")
    ap.add_argument("--calibrate", help="отдельный jsonl для среднего и масштаба z")
    ap.add_argument("--out", default="markers.csv")
    ap.add_argument("--z_thr", type=float, default=2.0)
    ap.add_argument("--min_authors", type=int, default=3)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--scheme", choices=("l2r", "word", "stride"), default="l2r")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--quantize", action="store_true")
    ap.add_argument("--ignore_file")
    ap.add_argument("--device")
    args = ap.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(os.cpu_count() or 1)
    words = list(DEFAULT_IGNORE)
    if args.ignore_file:
        with open(args.ignore_file, encoding="utf-8-sig") as f:
            words += [line.strip() for line in f if line.strip()]
    ignore = IgnoreList(words)
    records = read_jsonl(args.input)
    calibrate = read_jsonl(args.calibrate) if args.calibrate else None
    if not records:
        raise SystemExit(f"в {args.input} нет текстов для маркеров")
    scorer = DomainDiffScorer(
        args.high, {"high": args.high, "low": args.low},
        device=args.device, batch_size=args.batch_size, max_len=args.max_len,
        scheme=args.scheme, stride=args.stride, quantize=args.quantize, load_base=False,
    )
    rows, stats = extract_markers(scorer, records, args.z_thr, args.min_authors, ignore, calibrate)
    write_markers(rows, args.out)
    n_high = sum(r["side"] == "high" for r in rows)
    n_low = sum(r["side"] == "low" for r in rows)
    print(f"основ {len(rows)}, строгий high={n_high}, строгий low={n_low} -> {args.out}")
    print("это лексический сдвиг двух моделей, а не измерение черты автора")
    meta_path = os.path.splitext(args.out)[0] + ".json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "z_thr": args.z_thr, "scheme": args.scheme, "n_stems": len(rows),
            "n_high": n_high, "n_low": n_low,
            "center_scale": {k: list(v) for k, v in stats.items()},
        }, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
