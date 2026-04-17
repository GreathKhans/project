from app import SemanticImageSearchApp
from visualization import show_results


def main():
    app = SemanticImageSearchApp(
        images_dir="data/images",
        captions_csv="data/caption.csv",
        max_images=200,
        use_description=True,
        batch_size=16
    )

    try:
        app.load_index(
            embeddings_path="image_embeddings.pt",
            rows_path="rows.pt",
            bm25_dir="bm25_index"
        )
        print("Loaded saved index.")
    except Exception as e:
        print(f"Saved index missing or corrupted ({e}). Building a new one...")
        app.build_index()
        app.save_index(
            embeddings_path="image_embeddings.pt",
            rows_path="rows.pt",
            bm25_dir="bm25_index"
        )
        print("Index saved.")

    while True:
        print("\n---------------------------")
        query = input("Enter search query (or 'exit'): ").strip()
        if query.lower() == "exit":
            break

        artist = input("Enter artist filter (optional): ").strip()

        results = app.search_hybrid(
            query=query,
            artist=artist,
            top_k=3
        )

        if not results:
            print("No results found.")
            continue

        print("\nHybrid results:")
        for r in results:
            print(f"Hybrid rank: {r.get('rank')}")
            print(f"Image ID: {r.get('image_id')}")
            print(f"Artist: {r.get('artist_name')}")
            print(f"CLIP rank: {r.get('clip_rank')}")
            print(f"BM25 rank: {r.get('bm25_rank')}")
            print(f"RRF score: {r.get('rrf_score'):.6f}")
            print(f"Text: {r.get('text')}")
            print(f"Path: {r.get('image_path')}")
            print("-" * 40)

        show_results(results)


if __name__ == "__main__":
    main()