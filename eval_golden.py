import json
from pathlib import Path
import sys


project_root = Path(__file__).resolve().parent
src_path = project_root / "src"

sys.path.append(str(src_path))
from app import SemanticImageSearchApp


def hit_at_k(retrieved_ids, relevant_ids, k):
    retrieved_topk = retrieved_ids[:k]
    return int(any(img_id in relevant_ids for img_id in retrieved_topk))


def main():
    project_root = Path(__file__).resolve().parent

    golden_path = project_root / "data" / "golden_set.json"
    images_dir = project_root / "data" / "images"
    captions_csv = project_root / "data" / "caption.csv"
    embeddings_path = project_root / "image_embeddings.pt"
    rows_path = project_root / "rows.pt"

    with open(golden_path, "r", encoding="utf-8") as f:
        golden_set = json.load(f)

    app = SemanticImageSearchApp(
        images_dir=str(images_dir),
        captions_csv=str(captions_csv),
        max_images=200,   # daj None alebo celý počet, ak máš index pre full dataset
        use_description=True,
        batch_size=16
    )

    app.load_index(
        embeddings_path=str(embeddings_path),
        rows_path=str(rows_path)
    )

    total = len(golden_set)
    hit3_sum = 0
    hit5_sum = 0

    print("=== GOLDEN SET EVALUATION ===")

    for item in golden_set:
        query = item["query"]
        relevant_ids = set(item["relevant_ids"])

        results = app.search(query=query, artist="", top_k=5)
        retrieved_ids = [Path(str(r["image_id"])).stem for r in results]

        h3 = hit_at_k(retrieved_ids, relevant_ids, 3)
        h5 = hit_at_k(retrieved_ids, relevant_ids, 5)

        hit3_sum += h3
        hit5_sum += h5

        print()
        print("Query:", query)
        print("Relevant:", sorted(relevant_ids))
        print("Retrieved:", retrieved_ids)
        print(f"Hit@3: {h3} | Hit@5: {h5}")

    hit3 = hit3_sum / total if total > 0 else 0.0
    hit5 = hit5_sum / total if total > 0 else 0.0

    print()
    print("=== SUMMARY ===")
    print(f"Queries: {total}")
    print(f"Hit@3: {hit3:.3f} ({hit3_sum}/{total})")
    print(f"Hit@5: {hit5:.3f} ({hit5_sum}/{total})")


if __name__ == "__main__":
    main()