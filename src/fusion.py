def reciprocal_rank_fusion(rankings, id_key: str = "image_id", top_k: int = 5, k: int = 60):
    """
    Generic Reciprocal Rank Fusion for any number of retrievers.

    Expected input:
        rankings = {
            "clip": [{"image_id": ..., "score": ..., ...}],
            "bm25": [{"image_id": ..., "score": ..., ...}],
            "fgclip": [...],
        }

    Output keeps generic metadata and adds:
        - rrf_score
        - ranks: {source: rank}
        - scores: {source: score}
        - <source>_rank
        - <source>_score
    """
    fused_scores = {}
    payloads = {}
    rank_sources = {}
    score_sources = {}

    for source_name, results in rankings.items():
        if not results:
            continue

        for rank, item in enumerate(results, start=1):
            doc_id = item[id_key]

            if doc_id not in fused_scores:
                fused_scores[doc_id] = 0.0
                payloads[doc_id] = dict(item)
                rank_sources[doc_id] = {}
                score_sources[doc_id] = {}

            fused_scores[doc_id] += 1.0 / (k + rank)
            rank_sources[doc_id][source_name] = rank
            score_sources[doc_id][source_name] = item.get("score")

    fused = []
    for doc_id, score in fused_scores.items():
        item = dict(payloads[doc_id])
        item["rrf_score"] = float(score)
        item["ranks"] = dict(rank_sources[doc_id])
        item["scores"] = dict(score_sources[doc_id])
        item["source"] = "hybrid"

        for source_name, rank in rank_sources[doc_id].items():
            item[f"{source_name}_rank"] = rank
            item[f"{source_name}_score"] = score_sources[doc_id].get(source_name)

        fused.append(item)

    fused.sort(key=lambda x: x["rrf_score"], reverse=True)

    for i, item in enumerate(fused, start=1):
        item["rank"] = i

    return fused[:top_k]