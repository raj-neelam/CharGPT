"""Build data/sherlock.txt: 36 Sherlock Holmes short stories, cleaned for a character-level model.

    python fast/prepare_data.py

Arthur Conan Doyle's stories are in the public domain, so the text can live in a public repository.
The source files are Project Gutenberg editions, downloaded from the GITenberg mirror on GitHub.
Project Gutenberg's own header, licence and name are removed; only Doyle's text is kept.
"""
import collections
import re
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/GITenberg/"
BOOKS = [
    "The-Adventures-of-Sherlock-Holmes_1661/master/1661.txt",
    "The-Memoirs-of-Sherlock-Holmes_834/master/834.txt",
    "The-Return-of-Sherlock-Holmes_108/master/108.txt",
]
OUT = Path(__file__).resolve().parent.parent / "data" / "sherlock.txt"

KEEP = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \n.,;:!?'\"()-&")
HEADING = re.compile(r"^(adventure [ivxl]+\.|the adventure of\b|[ivxl]+\.$|chapter\b)", re.I)


def clean(raw):
    text = raw.replace("\r\n", "\n")
    text = re.split(r"\*\*\* START OF TH.*?\*\*\*\n", text, maxsplit=1)[1]
    text = re.split(r"\nEnd of the Project Gutenberg", text, maxsplit=1)[0]

    paragraphs = []
    for block in re.split(r"\n\s*\n", text):
        line = " ".join(block.split())                        # undo the fixed-width line wrapping
        line = re.sub(r"[_*]", "", line)                      # _italics_ and * * * separators
        line = line.replace("[", "(").replace("]", ")").replace("/", " ")
        line = re.sub(r" {2,}", " ", line).strip()
        line = "".join(c for c in line if c in KEEP)
        if not line or line in ("THE END", "CONTENTS:") or (HEADING.match(line) and len(line) < 70):
            continue
        paragraphs.append(line)

    # Everything before the first real sentence is the title page and the contents list.
    first = next(i for i, p in enumerate(paragraphs)
                 if p.startswith('"') or (len(p) > 200 and not p.startswith("I. ")))
    return "\n".join(paragraphs[first:])


def main():
    parts = []
    for book in BOOKS:
        with urllib.request.urlopen(BASE + book) as r:
            parts.append(clean(r.read().decode("latin-1")))
    text = "\n".join(parts) + "\n"
    OUT.write_text(text, encoding="utf-8", newline="\n")
    counts = collections.Counter(text)
    print(f"{OUT.name}: {len(text):,} characters, {len(counts)} different ones")
    print("rarest:", counts.most_common()[-8:])


if __name__ == "__main__":
    main()
