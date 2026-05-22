import pandas as pd
import re
from collections import Counter

class DatasetQueryExpansion:
    def __init__(self, captions_path):
        self.captions_path = captions_path
        self.word_freq = Counter()
        self._build_vocab()

    def _clean_text(self, text):
        text = text.lower()
        text = re.sub(r"[^a-z\s]", "", text)
        return text

    def _build_vocab(self):
        df = pd.read_csv(self.captions_path)

        # assume caption column is named "caption"
        for text in df["caption"].dropna():
            text = self._clean_text(text)
            words = text.split()
            self.word_freq.update(words)

    def expand(self, query, top_k=5):
        query_words = query.lower().split()

        # get most common dataset words
        common_words = [w for w, _ in self.word_freq.most_common(1000)]

        expanded = set(query_words)

        for q in query_words:
            # simple heuristic: add frequent dataset words that are related
            for w in common_words:
                if q in w or w in q:
                    expanded.add(w)

        return " ".join(list(expanded))