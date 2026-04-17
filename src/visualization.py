import matplotlib.pyplot as plt
from PIL import Image


def show_results(results):
    if not results:
        print("No results found.")
        return

    print("\nResults:")
    for i, r in enumerate(results, 1):
        print(f"\nHybrid Rank: {r.get('rank', i)}")
        print(" Image:", r.get("image_id"))
        print(" Artist:", r.get("artist_name"))
        print(" CLIP Rank:", r.get("clip_rank"))
        print(" BM25 Rank:", r.get("bm25_rank"))
        print(" RRF Score:", round(r.get("rrf_score", 0.0), 6))
        print(" Text:", r.get("text", "")[:160])

    cols = min(3, len(results))
    rows_count = (len(results) + cols - 1) // cols

    fig, axes = plt.subplots(rows_count, cols, figsize=(5 * cols, 6 * rows_count))

    if rows_count == 1 and cols == 1:
        axes = [axes]
    elif rows_count == 1:
        axes = list(axes)
    else:
        axes = axes.flatten()

    for ax, result in zip(axes, results):
        img = Image.open(result["image_path"]).convert("RGB")
        ax.imshow(img)
        ax.axis("off")

        hybrid_rank = result.get("rank")
        clip_rank = result.get("clip_rank")
        bm25_rank = result.get("bm25_rank")
        rrf_score = result.get("rrf_score", 0.0)

        title = (
            f"Hybrid #{hybrid_rank}\n"
            f"{result.get('image_id')}\n"
            f"{result.get('artist_name')}\n"
            f"CLIP={clip_rank} | BM25={bm25_rank}\n"
            f"RRF={rrf_score:.6f}"
        )

        ax.set_title(title, fontsize=10)

    for ax in axes[len(results):]:
        ax.axis("off")

    plt.tight_layout()
    plt.show(block=False)
    plt.pause(300)
    plt.close()