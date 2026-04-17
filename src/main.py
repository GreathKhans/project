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
        app.load_index()
        print("Loaded saved index.")
    except Exception as e:
        print(f"Saved index missing or corrupted ({e}). Building a new one...")
        app.build_index()
        app.save_index()
        print("Index saved.")

    while True:
        print("\n---------------------------")
        query = input("Enter search query (or 'exit'): ").strip()
        if query.lower() == "exit":
            break

        artist = input("Enter artist filter (optional): ").strip()

        results = app.search(query=query, artist=artist, top_k=3)
        show_results(results)


if __name__ == "__main__":
    main()