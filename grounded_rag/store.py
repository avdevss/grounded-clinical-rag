import hashlib
import json
import math
import re
from collections import Counter

from . import config
from .chunking import chunk_document
from .llm import embed

DENSE_WEIGHT = 0.6
LEXICAL_WEIGHT = 0.4
TITLE_BOOST = 0.15


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


STOPWORDS = set("a an and are as at be by for from has have in is it its of on or that the this to was were what which who with does do did can under".split())


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower()) if t not in STOPWORDS]


def _embed_text(chunk):
    return f"search_document: {chunk.title} / {chunk.section}: {chunk.text}"


def _key(chunk):
    return hashlib.sha1(_embed_text(chunk).encode()).hexdigest()


class VectorStore:
    def __init__(self):
        self.chunks = []
        self.vectors = []
        self.token_counts = []
        self.doc_freq = Counter()

    def add(self, chunks):
        cache = self._load_cache()
        missing = [c for c in chunks if _key(c) not in cache]
        if missing:
            for chunk, vector in zip(missing, embed([_embed_text(c) for c in missing])):
                cache[_key(chunk)] = vector
            self._save_cache(cache)
        for chunk in chunks:
            self.chunks.append(chunk)
            self.vectors.append(cache[_key(chunk)])
            counts = Counter(tokens(f"{chunk.title} {chunk.section} {chunk.text}"))
            self.token_counts.append(counts)
            self.doc_freq.update(counts.keys())

    def _bm25(self, query_tokens, k1=1.5, b=0.75):
        n = len(self.chunks)
        avg_len = sum(sum(c.values()) for c in self.token_counts) / max(n, 1)
        scores = []
        for counts in self.token_counts:
            length = sum(counts.values())
            score = 0.0
            for term in query_tokens:
                tf = counts.get(term)
                if not tf:
                    continue
                idf = math.log(1 + (n - self.doc_freq[term] + 0.5) / (self.doc_freq[term] + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avg_len))
            scores.append(score / (score + 3.0))
        return scores

    def _title_boost(self, query_tokens):
        docs_per_title_token = Counter()
        for chunk in {c.doc_id: c for c in self.chunks}.values():
            docs_per_title_token.update(set(tokens(chunk.title)))
        identifiers = {t for t in query_tokens if any(ch.isdigit() for ch in t) and docs_per_title_token[t] == 1}
        return [TITLE_BOOST if identifiers & set(tokens(c.title)) else 0.0 for c in self.chunks]

    def search(self, query, k=config.TOP_K, min_score=config.MIN_SIMILARITY):
        query_vector = embed([f"search_query: {query}"])[0]
        query_tokens = tokens(query)
        dense = [cosine(query_vector, v) for v in self.vectors]
        lexical = self._bm25(query_tokens)
        boost = self._title_boost(query_tokens)
        combined = [DENSE_WEIGHT * d + LEXICAL_WEIGHT * l + t for d, l, t in zip(dense, lexical, boost)]
        order = sorted(range(len(self.chunks)), key=lambda i: combined[i], reverse=True)
        return [(combined[i], self.chunks[i]) for i in order[:k] if combined[i] >= min_score]

    @staticmethod
    def _load_cache():
        if config.EMBED_CACHE.exists():
            return json.loads(config.EMBED_CACHE.read_text())
        return {}

    @staticmethod
    def _save_cache(cache):
        config.EMBED_CACHE.parent.mkdir(parents=True, exist_ok=True)
        config.EMBED_CACHE.write_text(json.dumps(cache))


def build_store(corpus_dir=config.CORPUS_DIR):
    store = VectorStore()
    chunks = []
    for path in sorted(corpus_dir.glob("*.md")):
        chunks.extend(chunk_document(path.stem, path.read_text()))
    store.add(chunks)
    return store
