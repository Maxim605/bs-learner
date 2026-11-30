"""Межгрупповые маркеры по трём независимым MLM (A, B и контроль).

Для каждого слова считается средний log P подтокенов (PLL-word-l2r из
scoring.DomainDiffScorer). Преимущество специализированной модели над
контролем: G_A = E[S_A - S_C], G_B = E[S_B - S_C]. Разница D = G_A - G_B.
Статистика считается по авторам: повторы одного автора усредняются, а
перестановки меток групп делаются на уровне авторов, а не строк.

Контрольная модель нужна, чтобы отличить «слово типично для группы» от
«слово вообще стало более ожидаемым после дообучения на этом корпусе»."""

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict

import numpy as np

from lexicon import IgnoreList, stem_ru
from scoring import robust_center_scale


def benjamini_hochberg(pvalues):
    """Поправка Бенджамини-Хохберга; на вход - список p, на выход - список q."""
    n = len(pvalues)
    if n == 0:
        return []
    ranked = sorted(range(n), key=lambda i: pvalues[i])
    adjusted = [0.0] * n
    previous = 1.0
    for rank in range(n, 0, -1):
        index = ranked[rank - 1]
        value = pvalues[index] * n / rank
        previous = min(previous, value)
        adjusted[index] = min(1.0, previous)
    return adjusted


def _eligible(word, keys=("female", "male", "control"), min_sub=1):
    if not word.get("is_word", True):
        return False
    if word.get("n_sub", 1) < min_sub:
        return False
    lp = word.get("lp") or {}
    if not all(key in lp for key in keys):
        return False
    return all(math.isfinite(float(value)) for value in lp.values())


def build_stem_matrix(records, pole_a="female", pole_b="male", control="control",
                      ignore=None, min_sub=1):
    """Сводит scored-jsonl в матрицы «основа x автор»: G_A, G_B, D и сырые lp."""
    ignore = ignore if ignore is not None else IgnoreList([])
    keys = (pole_a, pole_b, control)
    groups = {}
    slots = defaultdict(lambda: defaultdict(lambda: {
        "ga": 0.0, "gb": 0.0, "d": 0.0, "la": 0.0, "lb": 0.0, "lc": 0.0, "n": 0,
    }))
    forms = defaultdict(Counter)
    for record in records:
        group = record.get("group")
        if group not in (pole_a, pole_b):
            continue
        author = str(record.get("author_id"))
        groups.setdefault(author, group)
        for word in record.get("words", []):
            if not _eligible(word, ignore, min_sub):
                continue
            stem = stem_ru(word["text"])
            if not stem or stem in ignore:
                continue
            lp = word["lp"]
            a, b, c = float(lp[pole_a]), float(lp[pole_b]), float(lp[control])
            slot = slots[stem][author]
            slot["ga"] += a - c
            slot["gb"] += b - c
            slot["d"] += a - b
            slot["la"] += a
            slot["lb"] += b
            slot["lc"] += c
            slot["n"] += 1
            forms[stem][word["text"].lower()] += 1
    stems = sorted(slots)
    authors = sorted(groups)
    index = {author: i for i, author in enumerate(authors)}
    shape = (len(stems), len(authors))
    matrices = {key: np.full(shape, np.nan) for key in ("ga", "gb", "d", "la", "lb", "lc")}
    for si, stem in enumerate(stems):
        for author, slot in slots[stem].items():
            ai = index[author]
            for key in matrices:
                matrices[key][si, ai] = slot[key] / slot["n"]
    return {
        "stems": stems, "authors": authors, "groups": groups, "forms": forms,
        **matrices,
    }


def group_indices(matrix, pole_a="female", pole_b="male"):
    groups = matrix["groups"]
    return (
        [i for i, author in enumerate(matrix["authors"]) if groups[author] == pole_a],
        [i for i, author in enumerate(matrix["authors"]) if groups[author] == pole_b],
    )


def _means(values, indices):
    if not indices:
        return np.zeros(values.shape[0]), np.zeros(values.shape[0], dtype=int)
    block = values[:, indices]
    counts = np.isfinite(block).sum(axis=1)
    sums = np.nansum(block, axis=1)
    return np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0), counts


def _null_deltas(matrix, idx_a, idx_b, n_perm, seed):
    """Перестановка меток групп на уровне авторов, не на уровне строк."""
    rng = np.random.default_rng(seed)
    pooled = np.array(idx_a + idx_b, dtype=int)
    split = len(idx_a)
    nulls = np.empty((n_perm, len(matrix["stems"])))
    for p in range(n_perm):
        shuffled = rng.permutation(pooled)
        mean_a, _ = _means(matrix["d"], shuffled[:split].tolist())
        mean_b, _ = _means(matrix["d"], shuffled[split:].tolist())
        nulls[p] = mean_a - mean_b
    return nulls


def calibrate_d_threshold(matrix, pole_a="female", pole_b="male", alpha=0.05,
                          n_perm=200, seed=7):
    """Порог |D| по валидации без эффекта: семейный 1-alpha квантиль максимума."""
    idx_a, idx_b = group_indices(matrix, pole_a, pole_b)
    if len(idx_a) < 2 or len(idx_b) < 2 or not matrix["stems"]:
        return 0.0
    nulls = _null_deltas(matrix, idx_a, idx_b, max(20, n_perm), seed)
    peaks = np.max(np.abs(nulls), axis=1)
    return float(max(1e-6, np.quantile(peaks, 1.0 - alpha, method="higher")))


def compute_markers(matrix, pole_a="female", pole_b="male", d_thr=0.0, g_thr=0.0,
                    min_authors=2, alpha=0.05, n_perm=200, seed=42):
    """Один набор кандидатов. d_thr фиксируется заранее на валидации."""
    idx_a, idx_b = group_indices(matrix, pole_a, pole_b)
    n_perm = max(20, n_perm)
    ga_mean, ga_n = _means(matrix["ga"], idx_a)
    gb_mean, gb_n = _means(matrix["gb"], idx_b)
    da_mean, _ = _means(matrix["d"], idx_a)
    db_mean, _ = _means(matrix["d"], idx_b)
    delta = da_mean - db_mean
    observed = np.abs(delta)
    nulls = _null_deltas(matrix, idx_a, idx_b, n_perm, seed)
    p_perm = (1.0 + (np.abs(nulls) >= observed - 1e-12).sum(axis=0)) / (n_perm + 1.0)
    q = benjamini_hochberg(p_perm.tolist())

    rows = []
    for si, stem in enumerate(matrix["stems"]):
        if min(ga_n[si], gb_n[si]) < min_authors:
            continue
        values = [float(v) for v in matrix["d"][si, idx_a + idx_b] if math.isfinite(v)]
        center, scale = robust_center_scale(values)
        z_delta = (float(delta[si]) - center) / (scale or 1.0)
        ga, gb = float(ga_mean[si]), float(gb_mean[si])
        d = float(delta[si])
        side = ""
        if q[si] < alpha:
            if ga > g_thr and d > d_thr:
                side = pole_a
            elif gb > g_thr and d < -d_thr:
                side = pole_b
        n_tokens = sum(matrix["forms"][stem].values())
        rows.append({
            "stem": stem,
            "side": side,
            "n_authors": int(ga_n[si] + gb_n[si]),
            "n_tokens": n_tokens,
            "G_" + pole_a: ga,
            "G_" + pole_b: gb,
            "D": d,
            "z_D": z_delta,
            "p_perm": float(p_perm[si]),
            "q_bh": float(q[si]),
            "mean_lp_a": float(_means(matrix["la"], idx_a)[0][si]),
            "mean_lp_b": float(_means(matrix["lb"], idx_b)[0][si]),
            "mean_lp_control": float(_means(matrix["lc"], idx_a + idx_b)[0][si]),
            "forms": "|".join(word for word, _ in matrix["forms"][stem].most_common(5)),
        })
    rows.sort(key=lambda row: (-abs(row["D"]), row["stem"]))
    return rows


def write_markers(rows, path):
    if not rows:
        fields = ["stem", "side", "n_authors", "n_tokens", "D", "z_D", "p_perm", "q_bh", "forms"]
    else:
        fields = list(rows[0])
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter=";")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: (f"{value:.4f}" if isinstance(value, float) else value)
                for key, value in row.items()
            })


def background_counts(records, ignore=None):
    """Частоты основ для frequency-matched контрольного списка."""
    ignore = ignore if ignore is not None else IgnoreList([])
    counts = Counter()
    for record in records:
        for word in record.get("words", []):
            if not _eligible(word, ignore, 1):
                continue
            stem = stem_ru(word["text"])
            if stem and stem not in ignore:
                counts[stem] += 1
    return counts


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="scored jsonl с тремя lp на слово")
    ap.add_argument("--validation", help="scored jsonl для калибровки порога D")
    ap.add_argument("--out", required=True)
    ap.add_argument("--background", help="куда записать частоты основ")
    ap.add_argument("--pole_a", default="female")
    ap.add_argument("--pole_b", default="male")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--n_perm", type=int, default=500)
    ap.add_argument("--min_authors", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    records = read_jsonl(args.input)
    matrix = build_stem_matrix(records, args.pole_a, args.pole_b)
    threshold = 0.0
    if args.validation:
        validation = build_stem_matrix(read_jsonl(args.validation), args.pole_a, args.pole_b)
        threshold = calibrate_d_threshold(validation, args.pole_a, args.pole_b,
                                          args.alpha, args.n_perm, args.seed + 1)
    rows = compute_markers(matrix, args.pole_a, args.pole_b, threshold, 0.0,
                           args.min_authors, args.alpha, args.n_perm, args.seed)
    write_markers(rows, args.out)
    if args.background:
        with open(args.background, "w", encoding="utf-8") as f:
            json.dump(dict(background_counts(records)), f, ensure_ascii=False, indent=2)
    meta = {
        "input": args.input, "validation": args.validation,
        "pole_a": args.pole_a, "pole_b": args.pole_b,
        "d_threshold": threshold, "alpha": args.alpha, "n_perm": args.n_perm,
        "min_authors": args.min_authors, "seed": args.seed,
        "n_stems": len(rows),
        "n_side": {pole: sum(r["side"] == pole for r in rows)
                   for pole in (args.pole_a, args.pole_b)},
    }
    with open(args.out.replace(".csv", ".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
