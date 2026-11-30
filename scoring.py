"""Предразметка: кандидаты в выделения по цветам методики.

Для каждого слова lp — средний log P подтокена, а не сумма. Сумма завышала z
длинных слов: у слова из четырёх подтокенов порог z>=2 срабатывал в несколько
раз чаще, чем у однотокенного. z считается робастно (медиана и MAD), потому что
на коротком списке один выброс раздувает обычное СКО и сам себя не проходит.

Длинное предложение не обрезается: то, что не влезло в max_len, уходит в
следующее окно. Склейка фразы пропускает только служебные слова, запятая её рвёт.
Игнор-лист сравнивает основы: «инженером» снимается вместе с «инженер».
Красный цвет может стать основным, если его превышение своего порога больше,
чем превышение z у пересекающегося домена. Пересекающиеся спаны склеиваются
в одну цитату, а не отбрасываются.

Схема маскирования:
  l2r   — within-word слева направо (Kauf & Ivanova), по умолчанию;
  word  — всё слово маскируется одним проходом;
  stride — за проход маскируется каждое k-е слово окна (быстрее на длинных текстах).
"""
import argparse
import csv
import json
import os
import re
import statistics
from collections import defaultdict

import numpy as np
import torch

from lexicon import DEFAULT_IGNORE, IgnoreList, is_function_word
from model_io import load_mlm, load_tokenizer

ALNUM = re.compile(r"\w", re.UNICODE)
SENT_SPLIT = re.compile(r"[^.!?…\n]+[.!?…]*", re.UNICODE)
COLORS = {"yellow", "violet", "blue", "red"}
EXPERT_FIELDS = [
    "связь_с_нарративом", "тип_утверждения", "интерпретация",
    "альтернатива", "кластер_уровень_опоры", "проверочный_вопрос",
]


def robust_center_scale(vals):
    """Медиана и масштаб, устойчивые к одному большому выбросу.

    На D = 0, 0, 0, 10 обычное СКО даёт z = 1.73, и порог 2 выброс не пропускает.
    MAD здесь нулевая, поэтому масштаб — средняя абсолютная отклонение от медианы:
    z получается 4.
    """
    if not vals:
        return 0.0, 1.0
    med = statistics.median(vals)
    devs = [abs(v - med) for v in vals]
    mad = statistics.median(devs)
    if mad > 1e-8:
        scale = 1.4826 * mad
    else:
        mean_ad = sum(devs) / len(devs)
        scale = mean_ad if mean_ad > 1e-8 else 1.0
    return med, scale


def odd_threshold(vals, percentile):
    """Порог oddballness как граница хвоста, а не абсолютные 0.9.

    0.9 на зипфовом распределении — самый край словаря, а на эссе тем же
    числом красилось около 6% слов, включая обычные. percentile=99 берёт
    верхний 1% именно этого корпуса.
    """
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return 1.0
    if vals[0] == vals[-1]:
        # Хвоста нет: порог 0.9 здесь покрасил бы каждое слово.
        return 1.0
    tail = max(1, int(round(len(vals) * (100.0 - percentile) / 100.0)))
    tail = min(tail, len(vals))
    return vals[-tail]


def window_spans(n, bounds, body):
    """Полуинтервалы [start, end) по токенам. bounds — включительные (a, b) слов.

    Окно старается не резать слово. Каждое слово короче body целиком попадает
    хотя бы в одно окно, хвост текста не отбрасывается.
    """
    if n <= 0:
        return []
    body = max(1, body)
    if n <= body:
        return [(0, n)]
    spans = []
    s = 0
    guard = 0
    while s < n and guard <= n + 2:
        guard += 1
        e = min(n, s + body)
        if e < n:
            cut = e
            for a, b in bounds:
                if a < e <= b:
                    cut = a
                    break
            if cut > s:
                e = cut
        if e <= s:
            e = min(n, s + 1)
        spans.append((s, e))
        if e >= n:
            break
        stride = max(1, body // 2)
        nxt = max(s + 1, e - stride)
        snapped = nxt
        for a, b in bounds:
            if a < nxt <= b:
                snapped = a
                break
        s = e if snapped <= s else snapped
    return spans


def queries_for_word(positions, scheme):
    """Какие позиции замаскировать и какие прочитать для одного слова.

    l2r: для первого подтокена скрыто всё слово, для последнего — только он.
    word: один проход, скрыто всё слово, читаются все подтокены.
    """
    if not positions:
        return []
    if scheme == "word":
        return [(list(positions), list(positions))]
    if scheme == "l2r":
        return [(list(positions[i:]), [positions[i]]) for i in range(len(positions))]
    raise ValueError(f"неизвестная схема маскирования: {scheme}")


class DomainDiffScorer:
    def __init__(self, base, domains, device=None, batch_size=16, max_len=128,
                 scheme="l2r", stride=4, quantize=False, load_base=True):
        if scheme not in {"l2r", "word", "stride"}:
            raise ValueError(f"неизвестная схема маскирования: {scheme}")
        self.scheme = scheme
        self.stride = max(1, stride)
        self.quantize = quantize
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.max_len = max_len
        self.tok = load_tokenizer(base)
        if not self.tok.is_fast:
            raise ValueError("нужен быстрый токенизатор (offsets и word_ids)")
        self.domains = list(domains)
        self.models = {}
        if load_base:
            self.models["base"] = self._load(base)
        for name, path in domains.items():
            self.models[name] = self._load(path)

    def _load(self, path):
        model = load_mlm(path).to(self.device).eval()
        if self.quantize and self.device == "cpu":
            try:
                model = torch.quantization.quantize_dynamic(
                    model, {torch.nn.Linear}, dtype=torch.qint8)
            except Exception as exc:
                print(f"квантизация пропущена: {exc}")
        return model

    def _fragment(self, frag, shift):
        enc = self.tok(frag, return_offsets_mapping=True, add_special_tokens=False, truncation=False)
        ids, offs, wids = enc["input_ids"], enc["offset_mapping"], enc.word_ids()
        if not ids:
            return [], []
        order, tokens = [], {}
        for i, wid in enumerate(wids):
            if wid is None:
                continue
            if wid not in tokens:
                order.append(wid)
                tokens[wid] = []
            tokens[wid].append(i)
        bounds = [(wid, tokens[wid][0], tokens[wid][-1]) for wid in order]
        body = max(1, self.max_len - 2)
        spans = window_spans(len(ids), [(a, b) for _, a, b in bounds], body)
        windows = []
        for s, e in spans:
            seq = [self.tok.cls_token_id] + ids[s:e] + [self.tok.sep_token_id]
            groups = {}
            for wid, a, b in bounds:
                if a >= s and b < e:
                    groups[wid] = [1 + (i - s) for i in range(a, b + 1)]
            windows.append({"seq": seq, "groups": groups, "s": s, "e": e})
        covered = set()
        for w in windows:
            covered.update(w["groups"])
        for wid, a, b in bounds:
            if wid in covered or not windows:
                continue
            best, best_n = None, 0
            for wi, w in enumerate(windows):
                ov = max(0, min(b, w["e"] - 1) - max(a, w["s"]) + 1)
                if ov > best_n:
                    best, best_n = wi, ov
            if best is None:
                continue
            w = windows[best]
            pos = [1 + (i - w["s"]) for i in range(a, b + 1) if w["s"] <= i < w["e"]]
            if pos:
                w["groups"][wid] = pos
        chosen = {}
        for wi, w in enumerate(windows):
            center = (len(w["seq"]) - 1) / 2
            for wid, pos in w["groups"].items():
                dist = abs((sum(pos) / len(pos)) - center)
                key = (len(pos), -dist)
                prev = chosen.get(wid)
                if prev is None or key > prev[0]:
                    chosen[wid] = (key, wi, pos)
        words = []
        index_of = {}
        for wid in order:
            a, b = tokens[wid][0], tokens[wid][-1]
            s, e = offs[a][0], offs[b][1]
            surface = frag[s:e]
            words.append({
                "text": surface, "start": s + shift, "end": e + shift,
                "is_word": bool(ALNUM.search(surface)),
                "lp": {}, "lp_sum": {}, "odd": {}, "n_sub": 0,
            })
            index_of[wid] = len(words) - 1
        rows = []
        mask_id = self.tok.mask_token_id
        if self.scheme == "stride":
            for wi, w in enumerate(windows):
                assigned = []
                for wid, pos in w["groups"].items():
                    picked = chosen.get(wid)
                    if picked is None or picked[1] != wi:
                        continue
                    if not words[index_of[wid]]["is_word"]:
                        continue
                    assigned.append((wid, pos))
                buckets = defaultdict(list)
                for idx, item in enumerate(assigned):
                    buckets[idx % self.stride].append(item)
                for group in buckets.values():
                    seq = list(w["seq"])
                    queries = []
                    for wid, pos in group:
                        for p in pos:
                            seq[p] = mask_id
                            queries.append((index_of[wid], p, w["seq"][p]))
                    if queries:
                        rows.append((seq, queries))
        else:
            for wid, (_, wi, pos) in chosen.items():
                if not words[index_of[wid]]["is_word"]:
                    continue
                seq0 = windows[wi]["seq"]
                for mask_pos, query_pos in queries_for_word(pos, self.scheme):
                    seq = list(seq0)
                    for p in mask_pos:
                        seq[p] = mask_id
                    rows.append((seq, [(index_of[wid], p, seq0[p]) for p in query_pos]))
        return words, rows

    @torch.inference_mode()
    def _run(self, model, rows):
        out = []
        if not rows:
            return out
        norm = []
        for row in rows:
            if len(row) == 2:
                row = (0, row[0], row[1])
            norm.append(row)
        # Группируем по точной длине: на XPU маска с паддингом ломает Level Zero,
        # а последовательности одной длины можно прогонять без attention_mask.
        by_len = defaultdict(list)
        for i, (_, seq, _) in enumerate(norm):
            by_len[len(seq)].append(i)
        with torch.inference_mode():
            for length, idxs in by_len.items():
                for start in range(0, len(idxs), self.batch_size):
                    chunk = [norm[i] for i in idxs[start:start + self.batch_size]]
                    x = torch.tensor([seq for _, seq, _ in chunk],
                                     dtype=torch.long, device=self.device)
                    logp = model(input_ids=x).logits.float().log_softmax(-1)
                    # На XPU расширенная индексация по vocab расходует слишком много
                    # памяти; переносим логиты на CPU и выбираем позиции уже там.
                    arr = logp.cpu().numpy()
                    keys, lps, odds = [], [], []
                    for bi, (key, _, queries) in enumerate(chunk):
                        for k, pos, tgt in queries:
                            row = arr[bi, pos]
                            prob = np.exp(row)
                            keys.append(k)
                            lps.append(float(row[tgt]))
                            odds.append(float(np.maximum(0.0, prob - prob[tgt]).sum()))
                    out.extend(zip(keys, lps, odds))
        return out

    def score_text(self, text, essay_id=None):
        words, rows = [], []
        for m in SENT_SPLIT.finditer(text):
            frag = text[m.start():m.end()]
            if not frag.strip():
                continue
            part, part_rows = self._fragment(frag, m.start())
            shift = len(words)
            words.extend(part)
            for ids, queries in part_rows:
                rows.append((ids, [(k + shift, pos, tgt) for k, pos, tgt in queries]))
        if rows:
            for name, model in self.models.items():
                acc = defaultdict(lambda: [0.0, 0, 0.0])
                for key, lp, odd in self._run(model, rows):
                    bucket = acc[key]
                    bucket[0] += lp
                    bucket[1] += 1
                    if odd > bucket[2]:
                        bucket[2] = odd
                for key, (sm, n, odd) in acc.items():
                    words[key]["lp"][name] = sm / n
                    words[key]["lp_sum"][name] = sm
                    words[key]["odd"][name] = odd
                    words[key]["n_sub"] = n
        return {"id": essay_id, "text": text, "words": words}

    def score_text_batch(self, records):
        """Потонный перебор записей: отдаёт результат сразу после каждого текста."""
        for rec in records:
            yield self.score_text(rec.get("text", ""), essay_id=rec.get("id"))


def fit_stats(scored, domains, how="robust", ignore=None):
    ignore = ignore or IgnoreList()
    stats = {}
    for d in domains:
        vals = []
        for t in scored:
            for w in t["words"]:
                if not w["is_word"] or w["text"] in ignore:
                    continue
                if d in w.get("lp", {}) and "base" in w["lp"]:
                    vals.append(w["lp"][d] - w["lp"]["base"])
        if how == "mean":
            mu = statistics.fmean(vals) if vals else 0.0
            sd = statistics.pstdev(vals) if len(vals) > 1 else 1.0
            stats[d] = (mu, sd or 1.0)
        else:
            stats[d] = robust_center_scale(vals)
    return stats


def _gap_ok(words, left, right, max_gap):
    gap = range(left + 1, right)
    return len(gap) <= max_gap and all(is_function_word(words[g]["text"]) and words[g]["is_word"] for g in gap)


def annotate(item, stats, z_thr=2.0, odd_thr=0.9, max_gap=1, ignore=None):
    ignore = ignore if isinstance(ignore, IgnoreList) else IgnoreList(ignore or DEFAULT_IGNORE)
    words, phrases = item["words"], []
    for w in words:
        w["ignored"] = bool(w["is_word"] and w["text"] in ignore)
        base_odd = w.get("odd", {}).get("base", 0.0)
        w["odd_flag"] = bool(w["is_word"] and not w["ignored"] and w.get("n_sub") and base_odd >= odd_thr)
        w["D"], w["z"], w["flag"] = {}, {}, {}
    for d, (mu, sd) in stats.items():
        flagged = []
        scale = sd or 1.0
        for i, w in enumerate(words):
            if not w["is_word"] or d not in w.get("lp", {}) or "base" not in w["lp"]:
                w["flag"][d] = False
                continue
            D = w["lp"][d] - w["lp"]["base"]
            z = (D - mu) / scale
            w["D"][d] = D
            w["z"][d] = z
            w["flag"][d] = bool(not w["ignored"] and z >= z_thr)
            if w["flag"][d]:
                flagged.append(i)
        i = 0
        while i < len(flagged):
            j = i
            while j + 1 < len(flagged) and _gap_ok(words, flagged[j], flagged[j + 1], max_gap):
                j += 1
            if j > i:
                members = flagged[i:j + 1]
                a, b = words[members[0]], words[members[-1]]
                phrases.append({
                    "domain": d, "start": a["start"], "end": b["end"],
                    "text": item["text"][a["start"]:b["end"]],
                    "score": statistics.fmean(words[m]["z"][d] for m in members),
                    "n_flagged": len(members),
                })
            i = j + 1
    item["phrases"] = phrases
    return item


def _overlap(a, b):
    return a["start"] < b["end"] and b["start"] < a["end"]


def _cluster(cands):
    parent = list(range(len(cands)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            if _overlap(cands[i], cands[j]):
                parent[find(j)] = find(i)
    groups = defaultdict(list)
    for i, c in enumerate(cands):
        groups[find(i)].append(c)
    return list(groups.values())


def build_cards(item, color_of, z_thr=2.0, odd_thr=0.9):
    """Один фрагмент — одна карточка. Основной цвет у того сигнала, который
    сильнее превысил свой порог. Цитата — объединение пересекающихся спанов."""
    text, words = item["text"], item["words"]
    for w in words:
        cols = []
        for d, flag in w.get("flag", {}).items():
            if flag:
                c = color_of.get(d, "yellow")
                if c not in cols:
                    cols.append(c)
        if w.get("odd_flag") and "red" not in cols:
            cols.append("red")
        w["pred_colors"] = cols
    cand = []
    for p in item.get("phrases", []):
        cand.append({
            "start": p["start"], "end": p["end"], "domain": p["domain"],
            "score": p["score"], "level": "сочетание",
            "reason": f"доменная специфичность «{p['domain']}»: z={p['score']:+.1f}",
        })
    for w in words:
        for d, flag in w.get("flag", {}).items():
            if not flag:
                continue
            if any(c["domain"] == d and _overlap(c, w) for c in cand):
                continue
            cand.append({
                "start": w["start"], "end": w["end"], "domain": d,
                "score": w["z"][d], "level": "слово",
                "reason": f"доменная специфичность «{d}»: z={w['z'][d]:+.1f}",
            })
    for w in words:
        if not w.get("odd_flag"):
            continue
        cand.append({
            "start": w["start"], "end": w["end"], "domain": "red",
            "score": w["odd"]["base"], "level": "слово",
            "reason": f"нетипично для базовой модели: oddballness={w['odd']['base']:.2f}",
        })

    def excess(c):
        if c["domain"] == "red":
            return (c["score"] - odd_thr) / max(1e-6, 1.0 - odd_thr)
        return (c["score"] - z_thr) / max(z_thr, 1e-6)

    cards = []
    for cl in _cluster(cand):
        primary = max(cl, key=excess)
        start = min(c["start"] for c in cl)
        end = max(c["end"] for c in cl)
        n_words = sum(1 for w in words if w["is_word"] and w["start"] < end and start < w["end"])
        level = "сочетание" if n_words > 1 else "слово"
        color = "red" if primary["domain"] == "red" else color_of.get(primary["domain"], "yellow")
        code = "возможный разрыв / неожиданное слово" if color == "red" else "доменная специфичность"
        cards.append({
            "start": start, "end": end, "level": level, "color": color,
            "score": primary["score"], "code": code,
            "reasons": [primary["reason"]],
            "extra_codes": [c["reason"] for c in cl if c is not primary],
        })
    cards.sort(key=lambda k: k["start"])
    for n, k in enumerate(cards, 1):
        k["card_id"] = f"{item.get('id')}#{n}"
        k["quote"] = text[k["start"]:k["end"]]
        k["context"] = _sentence_of(text, k["start"], k["end"])
        k["position"] = f"{k['start']}-{k['end']}"
    item["cards"] = cards
    return cards


def _sentence_of(text, start, end):
    for m in SENT_SPLIT.finditer(text):
        if m.start() <= start < m.end():
            return m.group().strip()
    return text[max(0, start - 60):end + 60]


def write_cards_csv(items, path):
    cols = ["ID_фрагмента", "позиция", "цитата", "контекст", "уровень", "цвет",
            "код", "причина", "доп_коды", "score"] + EXPERT_FIELDS
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.writer(f, delimiter=";")
        wr.writerow(cols)
        for it in items:
            for k in it["cards"]:
                wr.writerow([
                    k["card_id"], k["position"], k["quote"], k["context"], k["level"],
                    k["color"], k["code"], "; ".join(k["reasons"]),
                    "; ".join(k["extra_codes"]), f"{k['score']:.2f}",
                ] + [""] * len(EXPERT_FIELDS))


def domain_vocab(items, domains, min_count=3, ignore=None):
    ignore = ignore or IgnoreList()
    agg = {d: defaultdict(lambda: [0, 0.0, 0.0]) for d in domains}
    for it in items:
        for w in it["words"]:
            if not w["is_word"] or w["text"] in ignore:
                continue
            for d in domains:
                if d not in w.get("z", {}):
                    continue
                a = agg[d][w["text"].lower()]
                a[0] += 1
                a[1] += w["D"][d]
                a[2] += w["z"][d]
    rows = [{"domain": d, "word": word, "count": n, "mean_D": sD / n, "mean_z": sz / n}
            for d in domains for word, (n, sD, sz) in agg[d].items() if n >= min_count]
    rows.sort(key=lambda r: (r["domain"], -r["mean_z"]))
    return rows


def read_inputs(path):
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            if path.endswith(".jsonl"):
                r = json.loads(line)
                out.append((str(r.get("id", n)), r["text"]))
            else:
                out.append((str(n), line))
    return out


def collect_odd_values(items, ignore):
    vals = []
    for t in items:
        for w in t["words"]:
            if w["is_word"] and w["text"] not in ignore and "base" in w.get("odd", {}):
                vals.append(w["odd"]["base"])
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--domain", action="append", required=True, help="имя=путь_к_модели")
    ap.add_argument("--color", action="append", default=[], help="имя_домена=yellow|violet|blue|red")
    ap.add_argument("--input", required=True)
    ap.add_argument("--calibrate", help="эссе того же задания для среднего и масштаба")
    ap.add_argument("--ignore_file", help="дополнительные слова, которые не выделять")
    ap.add_argument("--out", default="result.jsonl")
    ap.add_argument("--cards_out", default="cards.csv")
    ap.add_argument("--vocab_out", default="domain_vocab.csv")
    ap.add_argument("--z_thr", type=float, default=2.0)
    ap.add_argument("--z_stat", choices=("robust", "mean"), default="robust")
    ap.add_argument("--odd_thr", type=float, default=None, help="явный порог oddballness; иначе --odd_percentile")
    ap.add_argument("--odd_percentile", type=float, default=99.0)
    ap.add_argument("--max_gap", type=int, default=1)
    ap.add_argument("--min_count", type=int, default=3)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--scheme", choices=("l2r", "word", "stride"), default="l2r")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--quantize", action="store_true", help="динамическая квантизация Linear на CPU")
    ap.add_argument("--device")
    args = ap.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(os.cpu_count() or 1)
    domains = dict(s.split("=", 1) for s in args.domain)
    color_of = dict(s.split("=", 1) for s in args.color)
    bad = {c for c in color_of.values() if c not in COLORS}
    if bad:
        raise SystemExit(f"неизвестные цвета: {bad}")
    words = list(DEFAULT_IGNORE)
    if args.ignore_file:
        with open(args.ignore_file, encoding="utf-8-sig") as f:
            words += [line.strip() for line in f if line.strip()]
    ignore = IgnoreList(words)

    scorer = DomainDiffScorer(
        args.base, domains, args.device, args.batch_size, args.max_len,
        scheme=args.scheme, stride=args.stride, quantize=args.quantize,
    )
    inputs = read_inputs(args.input)
    scored = []
    for n, (i, t) in enumerate(inputs, 1):
        scored.append(scorer.score_text(t, i))
        if n == 1 or n % 5 == 0 or n == len(inputs):
            print(f"размечено {n}/{len(inputs)}", flush=True)
    if args.calibrate:
        ref = []
        cal = read_inputs(args.calibrate)
        for n, (i, t) in enumerate(cal, 1):
            ref.append(scorer.score_text(t, i))
            if n == 1 or n % 5 == 0 or n == len(cal):
                print(f"калибровка {n}/{len(cal)}", flush=True)
    else:
        ref = scored
    if args.odd_thr is None:
        odd_thr = odd_threshold(collect_odd_values(ref, ignore), args.odd_percentile)
        odd_src = f"перцентиль {args.odd_percentile:g}"
    else:
        odd_thr = args.odd_thr
        odd_src = "явный порог"
    stats = fit_stats(ref, scorer.domains, args.z_stat, ignore)
    items = []
    for it in scored:
        annotate(it, stats, args.z_thr, odd_thr, args.max_gap, ignore)
        build_cards(it, color_of, args.z_thr, odd_thr)
        items.append(it)

    with open(args.out, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    write_cards_csv(items, args.cards_out)
    vocab = domain_vocab(items, scorer.domains, args.min_count, ignore)
    with open(args.vocab_out, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["domain", "word", "count", "mean_D", "mean_z"])
        wr.writeheader()
        wr.writerows(vocab)
    print(f"эссе={len(items)} карточек={sum(len(i['cards']) for i in items)} "
          f"схема={args.scheme} z={args.z_stat} odd={odd_thr:.3f} ({odd_src}) -> "
          f"{args.out}, {args.cards_out}, {args.vocab_out}")


if __name__ == "__main__":
    main()
