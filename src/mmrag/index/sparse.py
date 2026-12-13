import re

from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were "
    "what when where which who will with how does do can could would should you your i my me we our us".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    """Keyword search. Catches exact terms that embeddings blur: part numbers, codes, names."""

    def __init__(self):
        self._docs: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    def __len__(self) -> int:
        return len(self._docs)

    def add(self, texts: list[str]) -> None:
        self._docs.extend(tokenize(t) for t in texts)
        self._bm25 = BM25Okapi(self._docs) if self._docs else None

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        if self._bm25 is None:
            return []
        terms = tokenize(query)
        if not terms:
            return []
        scores = self._bm25.get_scores(terms)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(i, float(scores[i])) for i in ranked if scores[i] > 0]


class ElasticsearchBM25:
    """Same interface backed by Elasticsearch, for corpora too large to hold in memory.

    Requires ``pip install .[elasticsearch]``. Positions map to chunk order via the ``pos`` field.
    """

    def __init__(self, url: str, index: str = "mmrag-chunks"):
        from elasticsearch import Elasticsearch

        self._es = Elasticsearch(url)
        self._index = index
        self._count = 0

    def __len__(self) -> int:
        return self._count

    def add(self, texts: list[str]) -> None:
        from elasticsearch.helpers import bulk

        actions = (
            {"_index": self._index, "_id": self._count + i, "pos": self._count + i, "text": t}
            for i, t in enumerate(texts)
        )
        bulk(self._es, actions, refresh=True)
        self._count += len(texts)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        res = self._es.search(index=self._index, size=k, query={"match": {"text": query}})
        return [(hit["_source"]["pos"], hit["_score"]) for hit in res["hits"]["hits"]]
