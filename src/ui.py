import gradio as gr
import requests

API_URL = "http://localhost:8000/search"


def search(query, artist, mode, clip_threshold, bm25_threshold):
    response = requests.post(API_URL, json={
        "query": query,
        "artist": artist,
        "top_k": 3,
        "mode": mode,
        "clip_threshold": clip_threshold,
        "bm25_threshold": bm25_threshold
    })

    data = response.json()["results"]

    if not data:
        return [], "No sufficiently relevant results found."

    gallery = []

    for r in data:
        explanation = (
            f"{r['title']} | {r['artist_name']} | "
            f"score: {r['score']:.3f} | source: {r.get('source')}"
        )

        if r.get("clip_score") is not None:
            explanation += f" | CLIP: {r['clip_score']:.3f}"

        if r.get("bm25_score") is not None:
            explanation += f" | BM25: {r['bm25_score']:.3f}"

        if r.get("clip_rank") is not None:
            explanation += f" | CLIP rank: {r['clip_rank']}"

        if r.get("bm25_rank") is not None:
            explanation += f" | BM25 rank: {r['bm25_rank']}"

        gallery.append((r["image_url"], explanation))

    return gallery, ""


with gr.Blocks() as demo:
    gr.Markdown("# Semantic Image Search")

    with gr.Row():
        query = gr.Textbox(label="Query")
        artist = gr.Textbox(label="Artist (optional)")

    mode = gr.Radio(
        choices=["clip", "bm25", "hybrid"],
        value="hybrid",
        label="Search mode"
    )

    with gr.Row():
        clip_threshold = gr.Slider(
            minimum=0.0,
            maximum=1.0,
            value=0.60,
            step=0.01,
            label="CLIP threshold"
        )

        bm25_threshold = gr.Slider(
            minimum=0.0,
            maximum=20.0,
            value=0.0,
            step=0.1,
            label="BM25 threshold"
        )

    btn = gr.Button("Search")

    message = gr.Markdown("")
    gallery = gr.Gallery(label="Results", columns=3)

    btn.click(
        fn=search,
        inputs=[query, artist, mode, clip_threshold, bm25_threshold],
        outputs=[gallery, message]
    )

demo.launch()