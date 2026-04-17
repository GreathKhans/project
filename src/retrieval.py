import torch


class RetrievalEngine:
    def __init__(self, model, text_processor, device: str):
        self.model = model
        self.text_processor = text_processor
        self.device = device

    def _apply_keyword_penalty(self, query: str, rows, sims, penalty: float = 0.05):
        query_terms = [term.lower() for term in query.strip().split() if term.strip()]

        adjusted_sims = sims.clone()

        for i, row in enumerate(rows):
            text = row["text"].lower()

            if not any(term in text for term in query_terms):
                adjusted_sims[i] -= penalty

        return adjusted_sims

    def _apply_keyword_penalty_legacy(self, query: str, rows, sims, penalty: float = 0.03):
        query_terms = [term.lower() for term in query.strip().split() if term.strip()]
        adjusted_sims = sims.clone()

        for i, row in enumerate(rows):
            text = row["text"].lower()
            matches = sum(term in text for term in query_terms)
            missing = len(query_terms) - matches

            adjusted_sims[i] -= missing * penalty

        return adjusted_sims

    def search(self, query, image_embeddings, rows, top_k=3):
        text_emb = self.text_processor.encode_query(query, self.model, self.device)
        sims = (text_emb.cpu() @ image_embeddings.T).squeeze(0)

         #sims = self._apply_keyword_penalty(query, rows, sims, penalty=0.05)

        top_k = min(top_k, len(rows))
        values, indices = sims.topk(top_k)

        results = []
        for score, idx in zip(values, indices):
            item = rows[idx.item()]
            results.append({
                "image_id": item["image_id"],
                "artist_name": item["artist_name"],
                "text": item["text"],
                "image_path": item["image_path"],
                "score": score.item()
            })

        return results

    def search_filtered(self, query, filtered_embeddings, filtered_rows, top_k=3):
        if filtered_embeddings is None or len(filtered_rows) == 0:
            return []

        filtered_embeddings = torch.cat(filtered_embeddings, dim=0)

        text_emb = self.text_processor.encode_query(query, self.model, self.device)
        sims = (text_emb.cpu() @ filtered_embeddings.T).squeeze(0)

         #sims = self._apply_keyword_penalty(query, filtered_rows, sims, penalty=0.05)

        top_k = min(top_k, len(filtered_rows))
        values, indices = sims.topk(top_k)

        results = []
        for score, idx in zip(values, indices):
            item = filtered_rows[idx.item()]
            results.append({
                "image_id": item["image_id"],
                "artist_name": item["artist_name"],
                "text": item["text"],
                "image_path": item["image_path"],
                "score": score.item()
            })

        return results