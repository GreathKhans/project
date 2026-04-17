from pathlib import Path
import pickle

import bm25s


class BM25RetrievalEngine:
    def __init__(self, text_processor):
        self.text_processor = text_processor
        self.retriever = None
        self.corpus = None
        self.rows = None
        self.text_to_index = None

    def build_index(self, rows):
        self.rows = rows
        self.corpus = [row["text"] for row in rows]
        self.text_to_index = {text: i for i, text in enumerate(self.corpus)}

        corpus_tokens = bm25s.tokenize(self.corpus)
        self.retriever = bm25s.BM25()
        self.retriever.index(corpus_tokens)

    def save(self, directory: str):
        if self.retriever is None or self.rows is None:
            raise RuntimeError("No BM25 index to save. Call build_index() first.")

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        self.retriever.save(str(directory), corpus=self.corpus)

        with open(directory / "rows.pkl", "wb") as f:
            pickle.dump(self.rows, f)

    def load(self, directory: str):
        directory = Path(directory)

        if not directory.exists():
            raise FileNotFoundError(f"Missing BM25 directory: {directory}")

        self.retriever = bm25s.BM25.load(str(directory), load_corpus=True)

        with open(directory / "rows.pkl", "rb") as f:
            self.rows = pickle.load(f)

        self.corpus = [row["text"] for row in self.rows]
        self.text_to_index = {text: i for i, text in enumerate(self.corpus)}

    def _resolve_row(self, doc_ref):
        # case 1: integer-like doc id (Python int, float, NumPy int)
        try:
            idx = int(doc_ref)
            return self.rows[idx]
        except (TypeError, ValueError, OverflowError):
            pass

        # case 2: string doc text
        if isinstance(doc_ref, str):
            idx = self.text_to_index.get(doc_ref)
            if idx is not None:
                return self.rows[idx]

        # case 3: dict returned by bm25s
        if isinstance(doc_ref, dict):
            if "image_id" in doc_ref:
                for row in self.rows:
                    if row["image_id"] == doc_ref["image_id"]:
                        return row

            if "text" in doc_ref:
                idx = self.text_to_index.get(doc_ref["text"])
                if idx is not None:
                    return self.rows[idx]

        raise ValueError(f"Unsupported BM25 result reference: {doc_ref!r}")

    def search(self, query: str, top_k: int = 5):
        if self.retriever is None or self.rows is None:
            raise RuntimeError("BM25 index not built. Call build_index() first.")

        query_tokens = bm25s.tokenize(query)

        results, scores = self.retriever.retrieve(
            query_tokens,
            k=min(top_k, len(self.rows))
        )

        doc_refs = results[0]
        doc_scores = scores[0]

        output = []
        for rank, (doc_ref, score) in enumerate(zip(doc_refs, doc_scores), start=1):
            item = self._resolve_row(doc_ref)

            output.append({
                "rank": rank,
                "image_id": item["image_id"],
                "artist_name": item["artist_name"],
                "text": item["text"],
                "image_path": item["image_path"],
                "score": float(score),
                "source": "bm25"
            })

        return output