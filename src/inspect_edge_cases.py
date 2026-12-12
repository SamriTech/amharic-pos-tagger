import gzip

WIC_PATH = "data/raw/wic.vert.gz"

with gzip.open(WIC_PATH, "rt", encoding="utf-8", errors="replace") as f:
    lines = [line.rstrip("\r\n") for line in f]

def show_context(target_ln, radius=2):
    print(f"--- Context around line {target_ln} ---")
    for idx in range(max(0, target_ln - 1 - radius), min(len(lines), target_ln + radius)):
        print(f"  {idx+1}: {lines[idx]}")

# 1. Line 10941 (['።', '::']) and first two '1'/'75' lines
show_context(10941)
show_context(34243)
show_context(42943)

# 2. First two empty-token lines
show_context(20093)
show_context(23201)

# 3. Check '.' and '?' and '!'
print("\n--- PUNC '.' or '!' or any '?' tokens ---")
for idx, line in enumerate(lines, start=1):
    if line.startswith("<"):
        continue
    parts = line.split("\t")
    if len(parts) >= 2:
        w, t = parts[0], parts[1]
        if (t == "PUNC" and w in {".", "!"}) or "?" in w:
            print(f"  Line {idx}: {parts}")
            