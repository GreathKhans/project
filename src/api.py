from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.app import SemanticImageSearchApp


app = FastAPI()

app.mount("/images", StaticFiles(directory="data/images"), name="images")

search_app = SemanticImageSearchApp(
    images_dir="data/images",
    captions_csv="data/caption.csv",
    max_images=200,
    use_description=True,
    batch_size=16,
    enable_fgclip=True,
    enable_elip=True,
)

try:
    search_app.load_index(
        embeddings_path="image_embeddings.pt",
        rows_path="rows.pt",
        bm25_dir="bm25_index",
        fgclip_embeddings_path="fgclip_image_embeddings.pt",
    )
    print("Index loaded")
except Exception as e:
    print("Building index...")
    print("Reason:", e)

    search_app.build_index()

    search_app.save_index(
        embeddings_path="image_embeddings.pt",
        rows_path="rows.pt",
        bm25_dir="bm25_index",
        fgclip_embeddings_path="fgclip_image_embeddings.pt",
    )


class SearchRequest(BaseModel):
    query: str
    artist: str = ""
    top_k: int = 3

    clip_threshold: float = 0.0
    bm25_threshold: float = 0.0
    fgclip_threshold: float = 0.0

    retrievers: Optional[List[str]] = None
    fusion_method: str = "rrf"
    reranker: str = "none"
    candidate_k: int = 50

    mode: str = "hybrid"


def _to_float_or_none(value):
    if value is None:
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@app.post("/search")
def search(req: SearchRequest):
    try:
        if req.retrievers:
            results = search_app.search_multi(
                query=req.query,
                artist=req.artist,
                top_k=req.top_k,
                retrievers=req.retrievers,
                candidate_k=req.candidate_k,
                clip_threshold=req.clip_threshold,
                bm25_threshold=req.bm25_threshold,
                fgclip_threshold=req.fgclip_threshold,
                fusion_method=req.fusion_method,
                reranker=req.reranker,
            )
        else:
            results = search_app.search_hybrid(
                query=req.query,
                artist=req.artist,
                top_k=req.top_k,
                clip_threshold=req.clip_threshold,
                bm25_threshold=req.bm25_threshold,
                mode=req.mode,
            )

    except (ValueError, RuntimeError, NotImplementedError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    if results is None:
        results = []

    output = []

    for r in results:
        image_path = r.get("image_path", "")
        filename = Path(image_path).name if image_path else r.get("image_id", "")

        scores = r.get("scores", {}) or {}
        ranks = r.get("ranks", {}) or {}

        final_score = (
            r.get("elip_score")
            if r.get("elip_score") is not None
            else r.get("rrf_score")
            if r.get("rrf_score") is not None
            else r.get("score", 0.0)
        )

        output.append(
            {
                "image_id": r.get("image_id"),
                "title": r.get("text", "")[:60],
                "artist_name": r.get("artist_name", ""),
                "image_url": f"http://localhost:8000/images/{filename}",

                "score": float(final_score),
                "rrf_score": _to_float_or_none(r.get("rrf_score")),
                "union_score": _to_float_or_none(r.get("union_score")),
                "elip_score": _to_float_or_none(r.get("elip_score", scores.get("elip"))),

                "scores": scores,
                "ranks": ranks,

                "clip_score": _to_float_or_none(r.get("clip_score", scores.get("clip"))),
                "raw_clip_score": _to_float_or_none(r.get("raw_clip_score")),
                "clip_rank": r.get("clip_rank", ranks.get("clip")),

                "bm25_score": _to_float_or_none(r.get("bm25_score", scores.get("bm25"))),
                "bm25_rank": r.get("bm25_rank", ranks.get("bm25")),

                "fgclip_score": _to_float_or_none(r.get("fgclip_score", scores.get("fgclip"))),
                "raw_fgclip_score": _to_float_or_none(r.get("raw_fgclip_score")),
                "fgclip_rank": r.get("fgclip_rank", ranks.get("fgclip")),

                "elip_rank": r.get("elip_rank", ranks.get("elip")),
                "fusion_method": r.get("fusion_method", req.fusion_method),
                "reranker": r.get("reranker", req.reranker),
                "source": r.get("source", "hybrid"),
            }
        )

    return {"results": output}