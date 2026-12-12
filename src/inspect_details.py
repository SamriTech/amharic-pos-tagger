import gzip
from collections import Counter

WIC_PATH = "data/raw/wic.vert.gz"

two_col_lines = []
punc_tokens = Counter()
all_tags = Counter()
empty_fields = []
angle_lines = Counter()

with gzip.open(WIC_PATH, "rt", encoding="utf-8", errors="replace") as f:
    for line_no, raw_line in enumerate(f, start=1):
        line = raw_line.rstrip("\r\n")
        stripped = line.strip()

        if not stripped:
            continue

        if stripped.startswith("<"):
            head = stripped.split()[0]
            angle_lines[head] += 1
            continue

        parts = line.split("\t")
        if len(parts) == 2:
            two_col_lines.append((line_no, parts))

        if len(parts) >= 2:
            word, tag = parts[0], parts[1]
            if not word.strip() or not tag.strip():
                empty_fields.append((line_no, parts))
            all_tags[tag] += 1
            if tag == "PUNC":
                punc_tokens[word] += 1

print("=== ALL LINES STARTING WITH '<' ===")
for k, v in angle_lines.most_common():
    print(f"  {k}: {v}")

print(f"\n=== ALL {len(two_col_lines)} TWO-COLUMN LINES ===")
for ln, parts in two_col_lines:
    print(f"  Line {ln}: {parts}")

print(f"\n=== EMPTY WORD/TAG FIELDS ({len(empty_fields)}) ===")
for ln, parts in empty_fields[:20]:
    print(f"  Line {ln}: {parts}")

print("\n=== ALL PUNC TOKENS ===")
for w, c in punc_tokens.most_common():
    print(f"  {repr(w)} : {c}")

print(f"\n=== ALL UNIQUE TAGS ({len(all_tags)}) ===")
for t, c in all_tags.most_common():
    print(f"  {t}: {c}")
    