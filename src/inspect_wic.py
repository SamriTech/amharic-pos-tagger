import gzip
import hashlib
from collections import Counter

WIC_PATH = "data/raw/wic.vert.gz"

sha256 = hashlib.sha256()
with open(WIC_PATH, "rb") as f:
    for chunk in iter(lambda: f.read(8192), b""):
        sha256.update(chunk)
print("File SHA-256:", sha256.hexdigest())

markup_tags = Counter()
col_counts = Counter()
first_50_lines = []
weird_lines = []

with gzip.open(WIC_PATH, "rt", encoding="utf-8", errors="replace") as f:
    for line_no, raw_line in enumerate(f, start=1):
        line = raw_line.rstrip("\r\n")
        if line_no <= 50:
            first_50_lines.append((line_no, line))

        stripped = line.strip()
        if not stripped:
            col_counts["EMPTY_LINE"] += 1
            continue

        if stripped.startswith("<") and stripped.endswith(">"):
            tag_head = stripped.split()[0].lstrip("<").rstrip(">")
            markup_tags[tag_head] += 1
            continue

        parts = line.split("\t")
        col_counts[f"{len(parts)}_cols"] += 1

        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            if len(weird_lines) < 15:
                weird_lines.append((line_no, parts))

print("\n=== FIRST 50 LINES ===")
for ln, txt in first_50_lines:
    print(f"{ln:3d}: {txt}")

print("\n=== MARKUP TAGS FOUND ===")
for tag, count in markup_tags.most_common():
    print(f"  <{tag}> : {count}")

print("\n=== TOKEN LINE COLUMN COUNTS ===")
for k, count in col_counts.most_common():
    print(f"  {k} : {count}")

print("\n=== SAMPLE WEIRD / NON-2-COL LINES (up to 15) ===")
for ln, parts in weird_lines:
    print(f"  Line {ln}: {parts}")
    