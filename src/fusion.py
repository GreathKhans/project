def reciprocal_rank_fusion(rankings, id_key: str = "image_id", top_k: int = 5, k: int = 60):
    fused_scores = {}
    payloads = {}
    rank_sources = {}

    for source_name, results in rankings.items():
        for rank, item in enumerate(results, start=1):
            doc_id = item[id_key]

            if doc_id not in fused_scores:
                fused_scores[doc_id] = 0.0
                payloads[doc_id] = dict(item)
                rank_sources[doc_id] = {}

            fused_scores[doc_id] += 1.0 / (k + rank)
            rank_sources[doc_id][source_name] = rank

    fused = []
    for doc_id, score in fused_scores.items():
        item = dict(payloads[doc_id])
        item["rrf_score"] = float(score)
        item["clip_rank"] = rank_sources[doc_id].get("clip")
        item["bm25_rank"] = rank_sources[doc_id].get("bm25")
        item["source"] = "hybrid"
        fused.append(item)

    fused.sort(key=lambda x: x["rrf_score"], reverse=True)

    for i, item in enumerate(fused, start=1):
        item["rank"] = i

    return fused[:top_k]