import re
from typing import List

# Punctuation characters to separate as standalone tokens (matching WIC style).
# Periods '.' are only split when not between two digits (e.g., keep 6.8 or 8.5621 together).
ETHIOPIC_PUNCT = "።፣፤፥፦፧፨፡"
STANDARD_PUNCT = r"!?,;:\"'()\[\]{}«»“”‘’/"

TOKEN_SPLIT_RE = re.compile(
    rf"([{re.escape(ETHIOPIC_PUNCT + STANDARD_PUNCT)}]|(?<!\d)\.(?!\d))"
)
SENTENCE_END_RE = re.compile(r"(?<=[።!?])\s+|\n+")


def tokenize_sentence(text: str) -> List[str]:
    """Tokenise one raw Amharic sentence into words and standalone punctuation tokens."""
    if not text or not text.strip():
        return []
    spaced = TOKEN_SPLIT_RE.sub(r" \1 ", text.strip())
    return [tok for tok in spaced.split() if tok]


def split_sentences(text: str) -> List[str]:
    """Split a raw Amharic paragraph into sentences (helpful for CLI batch input & GPAC)."""
    if not text or not text.strip():
        return []
    parts = [p.strip() for p in SENTENCE_END_RE.split(text.strip()) if p.strip()]
    return parts


if __name__ == "__main__":
    # Quick self-test with sample Amharic sentences
    samples = [
        "ኢትዮጵያ በአፍሪካ ቀንድ የምትገኝ ሀገር ናት።",
        "ዛሬ በአዲስ አበባ 6.8 ሚሊየን ብር ወጪ ተደረገ፣ ግን ሥራው ገና አልተጠናቀቀም!",
    ]
    for s in samples:
        print("INPUT :", s)
        print("TOKENS:", tokenize_sentence(s))
        print()