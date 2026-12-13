"""Most-frequent-tag (MFT) baseline, estimated from the training split only.

Known word   -> its most frequent training tag.
Unknown word -> the most frequent training tag overall.

"Known" means the word is in the HMM's retained vocabulary V (training
frequency > k), so both systems treat exactly the same tokens as unknown.
Ties go to the tag that is more frequent overall, then alphabetical order.
"""

from collections import Counter, defaultdict
from typing import Collection, Dict, List, Sequence


class MostFrequentTagBaseline:
    def __init__(self, word_to_tag: Dict[str, str], default_tag: str):
        self.word_to_tag = word_to_tag
        self.default_tag = default_tag

    @classmethod
    def train(cls, train_sentences: Sequence[dict], vocabulary: Collection[str]) -> "MostFrequentTagBaseline":
        vocabulary = set(vocabulary)
        tag_totals: Counter = Counter()
        word_tags: Dict[str, Counter] = defaultdict(Counter)
        for sentence in train_sentences:
            for word, tag in zip(sentence["words"], sentence["tags"]):
                tag_totals[tag] += 1
                if word in vocabulary:
                    word_tags[word][tag] += 1
        if not tag_totals:
            raise ValueError("No training tokens supplied to the baseline")
        missing = vocabulary - word_tags.keys()
        if missing:
            raise ValueError(f"{len(missing)} vocabulary words never occur in the training split")

        default_tag = min(tag_totals, key=lambda t: (-tag_totals[t], t))
        word_to_tag = {
            word: min(counts, key=lambda t: (-counts[t], -tag_totals[t], t))
            for word, counts in word_tags.items()
        }
        return cls(word_to_tag, default_tag)

    def predict(self, words: Sequence[str]) -> List[str]:
        return [self.word_to_tag.get(word, self.default_tag) for word in words]
