from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles

from src.app import SemanticImageSearchApp

app = FastAPI()

app.mount("/images", StaticFiles(directory="data/images"), name="images")

search_app = SemanticImageSearchApp(
    images_dir="data/images",
    captions_csv="data/caption.csv",
    max_images=200,
    use_description=True,
    batch_size=16
)

try:
    search_app.load_index(
        embeddings_path="image_embeddings.pt",
        rows_path="rows.pt",
        bm25_dir="bm25_index"
    )
    print("Index loaded")
except Exception:
    print("Building index...")
    search_app.build_index()
    search_app.save_index(
        embeddings_path="image_embeddings.pt",
        rows_path="rows.pt",
        bm25_dir="bm25_index"
    )

class SearchRequest(BaseModel):
    query: str
    artist: str = ""
    top_k: int = 3
    clip_threshold: float = 0.0
    bm25_threshold: float = 0.0
    mode: str = "hybrid"


@app.post("/search")
def search(req: SearchRequest):

    # --- hlavné výsledky ---
    results = search_app.search_hybrid(
        query=req.query,
        artist=req.artist,
        top_k=req.top_k,
        clip_threshold=req.clip_threshold,
        bm25_threshold=req.bm25_threshold,
        mode=req.mode
    )

    # --- ZÍSKAJ BM25 MAPU (kvôli score) ---
    bm25_raw = search_app.search_bm25(
        query=req.query,
        artist=req.artist,
        top_k=100
    )
    bm25_map = {r["image_id"]: r["score"] for r in bm25_raw}

    output = []
    for r in results:
        filename = Path(r["image_path"]).name

        output.append({
            "image_id": r["image_id"],
            "title": r.get("text", "")[:60],
            "artist_name": r["artist_name"],
            "image_url": f"http://localhost:8000/images/{filename}",

            # RRF score
            "score": float(r.get("rrf_score", r.get("score", 0.0))),

            # CLIP
            "clip_score": r.get("clip_score"),
            "raw_clip_score": r.get("raw_clip_score"),

            # BM25 (doplnené z mapy)
            "bm25_score": bm25_map.get(r["image_id"]),

            # ranky
            "clip_rank": r.get("clip_rank"),
            "bm25_rank": r.get("bm25_rank"),

            "source": r.get("source", "hybrid")
        })

    return {"results": output}