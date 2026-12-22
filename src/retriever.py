"""BM25 keyword retrieval: the baseline that embeddings must beat later."""
import math
import re
from collections import Counter

STOPWORDS = set(
    "a an and are as at be been by can cannot could did do does for from had has "
    "have how i if in is it its me my not of on or our should so that the their "
    "then there this to was we what when where which who why will with would you "
    "your t s m ve".split()
)


def tokenize(text):
    text = text.lower().replace("wi-fi", "wifi")
    return [w for w in re.findall(r"[a-z0-9]+", text) if w not in STOPWORDS]


class BM25Retriever:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        # The file name is indexed too, because it carries the topic.
        self.counts = [
            Counter(tokenize(c.source.rsplit(".", 1)[0].replace("_", " ") + " " + c.text))
            for c in chunks
        ]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avg_length = sum(self.lengths) / len(chunks)
        self.doc_freq = Counter(term for c in self.counts for term in c)

    def _idf(self, term):
        n = self.doc_freq[term]
        return math.log(1 + (len(self.chunks) - n + 0.5) / (n + 0.5))

    def _score(self, terms, i):
        norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length)
        return sum(
            self._idf(t) * self.counts[i][t] * (self.k1 + 1) / (self.counts[i][t] + norm)
            for t in terms
        )

    def search(self, question, top_k=3):
        """Return [(chunk, score)], best first. No shared words means no result."""
        terms = set(tokenize(question))
        scored = [(c, self._score(terms, i)) for i, c in enumerate(self.chunks)]
        scored = [pair for pair in scored if pair[1] > 0]
        return sorted(scored, key=lambda pair: -pair[1])[:top_k]
