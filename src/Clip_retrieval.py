import torch


class RetrievalEngine:
    def __init__(self, model, text_processor, device: str):
        self.model = model
        self.text_processor = text_processor
        self.device = device

    def _apply_keyword_penalty(
        self,
        query: str,
        rows,
        sims,
        missing_penalty: float = 0.01,
        match_bonus: float = 0.005
    ):
        query_terms = [term.lower() for term in query.strip().split() if term.strip()]
        adjusted_sims = sims.clone()

        if not query_terms:
            return adjusted_sims

        for i, row in enumerate(rows):
            text = row["text"].lower()

            matches = sum(term in text for term in query_terms)
            missing = len(query_terms) - matches

            adjusted_sims[i] += matches * match_bonus
            adjusted_sims[i] -= missing * missing_penalty

        return adjusted_sims

    def search(self, query, image_embeddings, rows, top_k=5):
        query_emb = self.text_processor.encode_query(query, self.model, self.device)
        sims = (query_emb.cpu() @ image_embeddings.T).squeeze(0)

        sims = self._apply_keyword_penalty(
            query,
            rows,
            sims,
            missing_penalty=0.02,
            match_bonus=0.005
        )

        top_k = min(top_k, len(rows))
        values, indices = sims.topk(top_k)

        results = []
        for rank, (score, idx) in enumerate(zip(values, indices), start=1):
            item = rows[idx.item()]
            results.append({
                "rank": rank,
                "image_id": item["image_id"],
                "artist_name": item["artist_name"],
                "text": item["text"],
                "image_path": item["image_path"],
                "score": float(score.item()),
                "source": "clip"
            })

        return results

    def search_filtered(self, query, filtered_embeddings, filtered_rows, top_k=5):
        if filtered_embeddings is None or len(filtered_rows) == 0:
            return []

        filtered_embeddings = torch.cat(filtered_embeddings, dim=0)

        query_emb = self.text_processor.encode_query(query, self.model, self.device)
        sims = (query_emb.cpu() @ filtered_embeddings.T).squeeze(0) 

        sims = self._apply_keyword_penalty(
            query,
            filtered_rows,
            sims,
            missing_penalty=0.02,
            match_bonus=0.005
        )

        top_k = min(top_k, len(filtered_rows))
        values, indices = sims.topk(top_k)

        results = []
        for rank, (score, idx) in enumerate(zip(values, indices), start=1):
            item = filtered_rows[idx.item()]
            results.append({
                "rank": rank,
                "image_id": item["image_id"],
                "artist_name": item["artist_name"],
                "text": item["text"],
                "image_path": item["image_path"],
                "score": float(score.item()),
                "source": "clip"
            })

        return results