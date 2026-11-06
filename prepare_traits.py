"""Подготовка High/Low подвыборок Большой пятёрки для MLM.

RusPersonality в репозиторий не входит: лаборатория выдаёт его по запросу.
Скрипт принимает уже выгруженный jsonl или csv и убирает то, из-за чего
модель учит тему и шум вместо черты:

  * обманные тексты, неродной язык, подкорпус клинических групп;
  * ссылки, разметка, почти не-кириллические строки, точные дубли, очень короткие тексты;
  * жанр, который есть только у одного полюса черты;
  * авторов со средними баллами (по умолчанию остаются внешние квартили).

Один автор целиком попадает в train, discover или confirm. Discover нужен,
чтобы искать маркеры на текстах, которых не было в MLM. Confirm — чтобы
проверить частоты уже выбранных маркеров.
"""
import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

TRAITS = [
    ("extraversion", ("extraversion", "экстраверсия", "экстраверт", "e")),
    ("agreeableness", ("agreeableness", "доброжелательность", "a")),
    ("conscientiousness", ("conscientiousness", "сознательность", "добросовестность", "c")),
    ("neuroticism", ("neuroticism", "нейротизм", "невротизм", "n")),
    ("openness", ("openness", "открытость", "открытость_опыту", "o")),
    ("machiavellianism", ("machiavellianism", "макиавеллизм",)),
    ("narcissism", ("narcissism", "нарциссизм",)),
    ("psychopathy", ("psychopathy", "психопатия",)),
]
STABILITY_KEYS = ("emotional_stability", "эмоциональная_стабильность", "стабильность")
AUTHOR_KEYS = ("author_id", "author", "respondent_id", "respondent", "user_id", "userid", "id")
TEXT_KEYS = ("text", "essay", "content", "текст")
GENRE_KEYS = ("genre", "topic", "task", "тема", "жанр")
WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё]+")
URL_RE = re.compile(r"https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+")
TAG_RE = re.compile(r"<[^>]+>")
CLINICAL = ("шизо", "суиц", "suicide", "bipolar", "mental", "расстрой")
LANG_OK = {"ru", "rus", "russian", "русский", "рус"}


def norm_key(key):
    k = str(key).strip().lower().replace("ё", "е")
    return k.replace(" ", "_").replace("-", "_")


def flatten(row):
    out = {}
    for key, value in row.items():
        if isinstance(value, dict):
            for key2, value2 in value.items():
                out[norm_key(key2)] = value2
        else:
            out[norm_key(key)] = value
    return out


def parse_score(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip().replace(",", ".")
    if not s or s.lower() in {"na", "nan", "none", "null", "-"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def truthy(value):
    return str(value).strip().lower() in {"1", "true", "yes", "y", "да", "ложь", "deceptive", "lie"}


def falsy(value):
    return str(value).strip().lower() in {"0", "false", "no", "n", "нет"}


def read_bytes(path):
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def load_table(path, texts_dir=None):
    text = read_bytes(path)
    path = str(path)
    if path.endswith(".jsonl"):
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows
    sample = text[:8192]
    if sample.count("\t") > max(sample.count(";"), sample.count(",")):
        delim = "\t"
    elif sample.count(";") > sample.count(","):
        delim = ";"
    else:
        delim = ","
    rows = list(csv.DictReader(text.splitlines(), delimiter=delim))
    if texts_dir:
        root = Path(texts_dir)
        for row in rows:
            if any(row.get(k) for k in TEXT_KEYS):
                continue
            name = row.get("file") or row.get("filename") or row.get("path")
            if name:
                row["text"] = read_bytes(root / name)
    return rows


def clean_text(text):
    text = text.replace("\u00a0", " ").replace("\ufeff", "")
    text = URL_RE.sub(" ", text)
    text = TAG_RE.sub(" ", text)
    text = re.sub(r"[\u200b-\u200f]", "", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def n_words(text):
    return len(WORD_RE.findall(text))


def cyr_ratio(text):
    letters = re.findall(r"[A-Za-zА-Яа-яЁё]", text)
    if not letters:
        return 0.0
    cyr = re.findall(r"[А-Яа-яЁё]", text)
    return len(cyr) / len(letters)


def author_of(row, flat):
    for key in AUTHOR_KEYS:
        if flat.get(key) not in (None, ""):
            return str(flat[key])
    return None


def text_of(flat):
    for key in TEXT_KEYS:
        if flat.get(key):
            return str(flat[key])
    return ""


def genre_of(flat):
    for key in GENRE_KEYS:
        if flat.get(key) not in (None, ""):
            return norm_key(flat[key])
    return ""


def drop_reason(flat, text, min_words):
    for key in ("deceptive", "is_deceptive", "lie", "ложь"):
        if key in flat and truthy(flat[key]):
            return "deceptive"
    for key in ("truthful", "is_truthful"):
        if key in flat and falsy(flat[key]):
            return "deceptive"
    blob = " ".join(str(flat.get(k, "")) for k in ("subcorpus", "corpus", "diagnosis", "диагноз")).lower()
    if any(s in blob for s in CLINICAL):
        return "clinical"
    for key in ("native", "is_native", "native_speaker"):
        if key in flat and falsy(flat[key]):
            return "non_native"
    lang = flat.get("language") or flat.get("lang") or flat.get("язык")
    if lang not in (None, "") and norm_key(lang) not in LANG_OK:
        return "non_native"
    if n_words(text) < min_words:
        return "short"
    if cyr_ratio(text) < 0.5 and n_words(text) >= 20:
        return "latin"
    return None


def score_of(flat, aliases, stability_for_neuroticism=False):
    for alias in aliases:
        if alias in flat:
            score = parse_score(flat[alias])
            if score is not None:
                return score, False
    for alias in aliases:
        if len(alias) < 5:
            continue
        for key, value in flat.items():
            if key == alias or key.endswith("_" + alias):
                score = parse_score(value)
                if score is not None:
                    return score, False
    if stability_for_neuroticism:
        for key in STABILITY_KEYS:
            if key in flat:
                score = parse_score(flat[key])
                if score is not None:
                    return score, True
    return None, False


def prepare_records(rows, min_words=30):
    dropped = Counter()
    seen = set()
    kept = []
    for i, row in enumerate(rows):
        flat = flatten(row)
        text = clean_text(text_of(flat))
        reason = drop_reason(flat, text, min_words)
        if reason:
            dropped[reason] += 1
            continue
        key = text.casefold()
        if key in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(key)
        author = author_of(row, flat) or f"anon-{i}"
        kept.append({
            "author_id": author,
            "text": text,
            "genre": genre_of(flat),
            "flat": flat,
        })
    return kept, dropped


def percentile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    w = pos - lo
    return sorted_vals[lo] * (1 - w) + sorted_vals[hi] * w


def groups_at(author_score, q):
    scores = sorted(author_score.values())
    if not scores or scores[0] == scores[-1]:
        return [], [], scores[0] if scores else 0.0, scores[-1] if scores else 0.0
    if q >= 0.5 - 1e-9:
        med = percentile(scores, 0.5)
        low = [a for a, s in author_score.items() if s < med]
        high = [a for a, s in author_score.items() if s > med]
        if len(low) < 2 or len(high) < 2:
            ordered = sorted(author_score, key=lambda a: (author_score[a], a))
            half = len(ordered) // 2
            low, high = ordered[:half], ordered[-half:]
        return low, high, med, med
    lo, hi = percentile(scores, q), percentile(scores, 1 - q)
    if hi <= lo:
        return [], [], lo, hi
    low = [a for a, s in author_score.items() if s <= lo]
    high = [a for a, s in author_score.items() if s >= hi]
    if set(low) & set(high):
        return [], [], lo, hi
    return low, high, lo, hi


def choose_groups(author_score, quantile, min_authors):
    q = quantile
    used = q
    low, high, lo, hi = groups_at(author_score, q)
    while (len(low) < min_authors or len(high) < min_authors) and q < 0.5 - 1e-9:
        q = min(0.5, round(q + 0.05, 2))
        low, high, lo, hi = groups_at(author_score, q)
        used = q
    return low, high, lo, hi, used


def split_ids(ids, rng, discover_ratio=0.2, confirm_ratio=0.2):
    ids = list(ids)
    rng.shuffle(ids)
    n = len(ids)
    if n <= 1:
        return ids, [], []
    if n == 2:
        return [ids[0]], [ids[1]], []
    n_conf = max(1, int(round(n * confirm_ratio)))
    n_disc = max(1, int(round(n * discover_ratio)))
    while n_conf + n_disc > n - 1:
        if n_conf >= n_disc and n_conf > 0:
            n_conf -= 1
        elif n_disc > 0:
            n_disc -= 1
        else:
            break
    confirm = ids[:n_conf]
    discover = ids[n_conf:n_conf + n_disc]
    train = ids[n_conf + n_disc:]
    return train, discover, confirm


def majority_genre(docs):
    return Counter(d["genre"] for d in docs).most_common(1)[0][0]


def filter_genres(docs_by_author, high, low):
    warnings = []
    high_g = {d["genre"] for a in high for d in docs_by_author[a]}
    low_g = {d["genre"] for a in low for d in docs_by_author[a]}
    if not ((high_g | low_g) - {""}):
        return docs_by_author, high, low, warnings
    shared = high_g & low_g
    if not (shared - {""}):
        warnings.append("общих жанров нет, тексты оставлены; маркеры могут поймать тему, а не черту")
        return docs_by_author, high, low, warnings
    if shared == high_g | low_g:
        return docs_by_author, high, low, warnings
    dropped = sorted((high_g | low_g) - shared)
    warnings.append("жанры только одного полюса исключены: " + ", ".join(dropped or ["—"]))
    filtered = {}
    for author, docs in docs_by_author.items():
        keep = [d for d in docs if d["genre"] in shared]
        if keep:
            filtered[author] = keep
    high = [a for a in high if a in filtered]
    low = [a for a in low if a in filtered]
    return filtered, high, low, warnings


def take_budget(docs, budget, rng):
    docs = list(docs)
    rng.shuffle(docs)
    out, total = [], 0
    for doc in docs:
        if out and total >= budget:
            break
        out.append(doc)
        total += n_words(doc["text"])
        if total >= budget:
            break
    return out


def trait_split(records, trait, aliases, seed=42, quantile=0.25, min_authors=12,
                discover_ratio=0.2, confirm_ratio=0.2):
    docs_by_author = defaultdict(list)
    scores = defaultdict(list)
    invert = False
    for rec in records:
        score, inv = score_of(rec["flat"], aliases, stability_for_neuroticism=(trait == "neuroticism"))
        if score is None:
            continue
        invert = invert or inv
        if inv:
            score = -score
        scores[rec["author_id"]].append(score)
        docs_by_author[rec["author_id"]].append(rec)
    if len(scores) < 4:
        return None, f"для {trait} меньше 4 авторов с баллом"
    author_score = {a: sorted(v)[len(v) // 2] for a, v in scores.items()}
    low, high, lo, hi, used_q = choose_groups(author_score, quantile, min_authors)
    if len(low) < 2 or len(high) < 2:
        return None, f"для {trait} полюса не разделяются (low={len(low)}, high={len(high)})"
    warnings = []
    if used_q != quantile:
        warnings.append(f"квантиль расширен с {quantile:g} до {used_q:g}, чтобы набрать авторов")
    if invert:
        warnings.append("нейротизм получен как минус эмоциональной стабильности")
    docs_by_author, high, low, genre_warnings = filter_genres(docs_by_author, high, low)
    warnings.extend(genre_warnings)
    if len(low) < 2 or len(high) < 2:
        return None, f"после выравнивания жанров для {trait} не осталось двух полюсов"
    rng = random.Random(seed)
    buckets = {"high": defaultdict(list), "low": defaultdict(list)}
    for author in high:
        buckets["high"][majority_genre(docs_by_author[author])].append(author)
    for author in low:
        buckets["low"][majority_genre(docs_by_author[author])].append(author)
    parts = {"train": [], "discover": [], "confirm": []}
    group_of = {}
    for group, genres in buckets.items():
        for authors in genres.values():
            train, disc, conf = split_ids(authors, rng, discover_ratio, confirm_ratio)
            for author in train:
                parts["train"].append((author, group))
            for author in disc:
                parts["discover"].append((author, group))
            for author in conf:
                parts["confirm"].append((author, group))
            for author in authors:
                group_of[author] = group

    def pack(pairs):
        out = []
        for author, group in pairs:
            for doc in docs_by_author[author]:
                out.append({
                    "author_id": author, "text": doc["text"], "genre": doc["genre"], "group": group,
                })
        return out

    train_docs = pack(parts["train"])
    high_train = [d for d in train_docs if d["group"] == "high"]
    low_train = [d for d in train_docs if d["group"] == "low"]
    budget = min(
        sum(n_words(d["text"]) for d in high_train) or 0,
        sum(n_words(d["text"]) for d in low_train) or 0,
    )
    if budget:
        high_train = take_budget(high_train, budget, rng)
        low_train = take_budget(low_train, budget, rng)
    meta = {
        "trait": trait,
        "quantile": used_q,
        "threshold_low": lo,
        "threshold_high": hi,
        "inverted": invert,
        "authors_high": len(high),
        "authors_low": len(low),
        "train_high_docs": len(high_train),
        "train_low_docs": len(low_train),
        "train_high_words": sum(n_words(d["text"]) for d in high_train),
        "train_low_words": sum(n_words(d["text"]) for d in low_train),
        "discover_authors": len(parts["discover"]),
        "confirm_authors": len(parts["confirm"]),
        "warnings": warnings,
    }
    return {
        "meta": meta,
        "train_high": high_train,
        "train_low": low_train,
        "discover": pack(parts["discover"]),
        "confirm": pack(parts["confirm"]),
    }, None


def write_split(split, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("train_high", "train_low"):
        with (out / f"{name}.txt").open("w", encoding="utf-8", newline="\n") as f:
            for doc in split[name]:
                f.write(doc["text"].replace("\n", " ") + "\n")
    for name in ("discover", "confirm"):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for doc in split[name]:
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    with (out / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(split["meta"], f, ensure_ascii=False, indent=2)


def available_traits(records, requested=None):
    found = []
    for trait, aliases in TRAITS:
        if requested and trait not in requested:
            continue
        if any(score_of(rec["flat"], aliases, trait == "neuroticism")[0] is not None for rec in records):
            found.append((trait, aliases))
    return found


def run_prepare(rows, out_dir, traits=None, seed=42, quantile=0.25, min_authors=12, min_words=30):
    records, dropped = prepare_records(rows, min_words=min_words)
    found = available_traits(records, set(traits) if traits else None)
    if not found:
        raise SystemExit(
            "в таблице нет числовых шкал Большой пятёрки. Нужны колонки вроде "
            "extraversion / экстраверсия и текст. RusPersonality выдают по запросу "
            "на centr_rus_yaz@mail.ru, в этот репозиторий корпус не входит."
        )
    written = []
    for trait, aliases in found:
        split, err = trait_split(
            records, trait, aliases, seed=seed, quantile=quantile, min_authors=min_authors,
        )
        if err:
            print(err)
            continue
        write_split(split, Path(out_dir) / trait)
        written.append(split["meta"])
        print(f"{trait}: high={split['meta']['authors_high']} low={split['meta']['authors_low']} "
              f"train {split['meta']['train_high_words']}/{split['meta']['train_low_words']} слов "
              f"q={split['meta']['quantile']}")
        for msg in split["meta"]["warnings"]:
            print("  " + msg)
    summary = {"kept_docs": len(records), "dropped": dict(dropped), "traits": written}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with (Path(out_dir) / "prepare_report.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"документов осталось {len(records)}, снято {dict(dropped)}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="jsonl или csv с текстом и баллами")
    ap.add_argument("--texts_dir", help="каталог текстов, если в csv только имя файла")
    ap.add_argument("--out_dir", default="data/traits")
    ap.add_argument("--traits", help="через запятую, иначе все найденные шкалы")
    ap.add_argument("--quantile", type=float, default=0.25)
    ap.add_argument("--min_authors", type=int, default=12)
    ap.add_argument("--min_words", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rows = load_table(args.input, args.texts_dir)
    traits = [t.strip() for t in args.traits.split(",")] if args.traits else None
    run_prepare(rows, args.out_dir, traits, args.seed, args.quantile, args.min_authors, args.min_words)


if __name__ == "__main__":
    main()
