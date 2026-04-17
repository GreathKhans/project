import matplotlib.pyplot as plt
from PIL import Image


def show_results(results):
    if not results:
        print("No results found.")
        return

    print("\nResults:")
    for i, r in enumerate(results, 1):
        print(f"\nRank {i}")
        print(" Image:", r["image_id"])
        print(" Artist:", r["artist_name"])
        print(" Score:", round(r["score"], 4))
        print(" Text:", r["text"][:160])

    cols = min(3, len(results))
    rows_count = (len(results) + cols - 1) // cols

    fig, axes = plt.subplots(rows_count, cols, figsize=(5 * cols, 5 * rows_count))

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
        ax.set_title(
            f"{result['image_id']}\n{result['artist_name']}\nscore={result['score']:.3f}",
            fontsize=10
        )

    for ax in axes[len(results):]:
        ax.axis("off")

    plt.tight_layout()
    plt.show(block=False)
    plt.pause(300)
    plt.close()