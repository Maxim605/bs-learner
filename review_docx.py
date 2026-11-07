"""Правки эксперта в docx -> спаны в позициях эссе.

Эксперт открывает essays_marked.docx и подсвечивает своим цветом то, что
разметка пропустила. Скрипт находит абзацы эссе (заголовок «Эссе <id>»),
ищет абзац в тексте эссе и переводит подсвеченные куски в [start, end).

    python review_docx.py --docx essays_marked_проверенное.docx --highlight blue --out data/review_additions.jsonl
"""
import argparse
import json
import re
import zipfile
import xml.etree.ElementTree as ET

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def paragraphs(path):
    root = ET.fromstring(zipfile.ZipFile(path).read("word/document.xml"))
    for p in root.iter(W + "p"):
        runs = []
        for r in p.iter(W + "r"):
            text = "".join(x.text or "" for x in r.iter(W + "t"))
            hl = r.find(f"{W}rPr/{W}highlight")
            runs.append((text, hl.get(W + "val") if hl is not None else None))
        yield runs


def extract(docx_path, essays, highlight):
    out = {}
    current = None
    for runs in paragraphs(docx_path):
        text = "".join(t for t, _ in runs)
        m = re.fullmatch(r"\s*Эссе\s+(\S+)\s*", text)
        if m and m.group(1) in essays:
            current = m.group(1)
            continue
        if current is None or not any(h == highlight for _, h in runs):
            continue
        base = essays[current].find(text)
        if base < 0:
            continue
        pos, open_at = 0, None
        for t, h in runs + [("", None)]:
            if h == highlight and open_at is None:
                open_at = pos
            if h != highlight and open_at is not None:
                s, e = base + open_at, base + pos
                quote = essays[current][s:e]
                s += len(quote) - len(quote.lstrip())
                e -= len(quote) - len(quote.rstrip())
                if e > s:
                    out.setdefault(current, []).append({"start": s, "end": e, "color": "add",
                                                        "quote": essays[current][s:e]})
                open_at = None
            pos += len(t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", required=True)
    ap.add_argument("--essays", default="data/essays.jsonl")
    ap.add_argument("--highlight", default="blue")
    ap.add_argument("--out", default="data/review_additions.jsonl")
    args = ap.parse_args()
    essays = {}
    with open(args.essays, encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                essays[str(r["id"])] = r["text"]
    spans = extract(args.docx, essays, args.highlight)
    with open(args.out, "w", encoding="utf-8") as f:
        for eid, ss in spans.items():
            f.write(json.dumps({"id": eid, "spans": ss}, ensure_ascii=False) + "\n")
    print(f"эссе={len(spans)} спанов={sum(len(s) for s in spans.values())} -> {args.out}")


if __name__ == "__main__":
    main()
