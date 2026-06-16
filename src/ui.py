import gradio as gr
import requests
import pandas as pd
import matplotlib.pyplot as plt

API_URL = "http://localhost:8000/search"


CUSTOM_CSS = """
.main-title {
    padding: 10px 0 2px 0;
}

.subtitle {
    color: #555;
    margin-bottom: 16px;
}

.controls-card {
    border: 1px solid #d8d8d8;
    border-radius: 16px;
    padding: 18px 20px;
    margin: 18px 0;
    background: #ffffff;
}

.top-results-card {
    border: 2px solid #bdbdbd;
    border-radius: 18px;
    padding: 20px;
    margin: 22px 0;
    background: #ffffff;
}

.diagnostics-card {
    border: 1px solid #cfcfcf;
    border-radius: 18px;
    padding: 20px;
    margin: 22px 0;
    background: #f7f7f7;
}

.info-card {
    border: 1px solid #dddddd;
    border-radius: 14px;
    padding: 14px 18px;
    margin: 12px 0;
    background: #fbfbfb;
}

.info-card table {
    width: 100%;
}

.info-card th,
.info-card td {
    padding: 6px 10px;
}

.warning-box {
    border-left: 4px solid #999999;
    padding: 10px 14px;
    background: #f5f5f5;
    margin: 10px 0;
}

.small-note {
    font-size: 0.92rem;
    color: #666;
}
"""


def _safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


def build_main_gallery(results):
    gallery = []

    for r in results[:3]:
        explanation = (
            f"{r.get('title', '')} | {r.get('artist_name', '')} | "
            f"score: {_safe_float(r.get('score')):.3f} | "
            f"fusion: {r.get('fusion_method')} | reranker: {r.get('reranker')}"
        )

        scores = r.get("scores", {}) or {}
        ranks = r.get("ranks", {}) or {}

        for method, score in scores.items():
            if score is not None:
                explanation += f" | {method.upper()}: {_safe_float(score):.3f}"

        for method, rank in ranks.items():
            if rank is not None:
                explanation += f" | {method.upper()} rank: {rank}"

        gallery.append((r["image_url"], explanation))

    return gallery


def build_top10_gallery(results):
    gallery = []

    for i, r in enumerate(results[:10], start=1):
        caption = (
            f"#{i} | {r.get('title', '')} | "
            f"score: {_safe_float(r.get('score')):.3f}"
        )
        gallery.append((r["image_url"], caption))

    return gallery


def build_results_table(results):
    rows = []

    for i, r in enumerate(results[:10], start=1):
        scores = r.get("scores", {}) or {}
        ranks = r.get("ranks", {}) or {}

        row = {
            "final_rank": i,
            "image_id": r.get("image_id"),
            "title": r.get("title"),
            "artist": r.get("artist_name"),
            "final_score": round(_safe_float(r.get("score")), 4),
            "fusion_method": r.get("fusion_method"),
            "reranker": r.get("reranker"),
            "source": r.get("source"),
        }

        for method, score in scores.items():
            row[f"{method}_score"] = round(_safe_float(score), 4) if score is not None else None

        for method, rank in ranks.items():
            row[f"{method}_rank"] = rank

        rows.append(row)

    return pd.DataFrame(rows)


def build_score_plot(results):
    shown = results[:10]
    labels = [f"#{i + 1}" for i in range(len(shown))]
    scores = [_safe_float(r.get("score")) for r in shown]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, scores)
    ax.set_title("Final ranking score — Top 10")
    ax.set_xlabel("Final rank")
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    return fig


def build_rank_plot(results):
    shown = results[:10]
    methods = set()

    for r in shown:
        ranks = r.get("ranks", {}) or {}
        methods.update(ranks.keys())

    methods = sorted(methods)

    fig, ax = plt.subplots(figsize=(8, 4))

    if not methods:
        ax.text(0.5, 0.5, "No rank diagnostics available", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    x = list(range(1, len(shown) + 1))

    for method in methods:
        y = []
        for r in shown:
            rank = (r.get("ranks", {}) or {}).get(method)
            y.append(rank if rank is not None else None)

        ax.plot(x, y, marker="o", label=method.upper())

    ax.set_title("Retriever rank comparison — lower is better")
    ax.set_xlabel("Final rank")
    ax.set_ylabel("Rank inside retriever")
    ax.invert_yaxis()
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()

    return fig


def build_method_score_plot(results):
    shown = results[:10]
    method_scores = {}

    for r in shown:
        scores = r.get("scores", {}) or {}
        for method, score in scores.items():
            if score is None:
                continue
            method_scores.setdefault(method, []).append(_safe_float(score))

    fig, ax = plt.subplots(figsize=(8, 4))

    if not method_scores:
        ax.text(0.5, 0.5, "No score diagnostics available", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    methods = sorted(method_scores.keys())
    averages = [
        sum(method_scores[m]) / len(method_scores[m])
        for m in methods
    ]

    ax.bar([m.upper() for m in methods], averages)
    ax.set_title("Average retriever score in Top 10")
    ax.set_xlabel("Retriever")
    ax.set_ylabel("Average score")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    return fig


def build_method_summary(results, retrievers, candidate_k, fusion_method, reranker):
    if not results:
        return ""

    shown = results[:10]

    method_counts = {}
    rank_sums = {}
    score_sums = {}
    score_counts = {}

    for r in shown:
        ranks = r.get("ranks", {}) or {}
        scores = r.get("scores", {}) or {}

        for method, rank in ranks.items():
            method_counts[method] = method_counts.get(method, 0) + 1
            if rank is not None:
                rank_sums[method] = rank_sums.get(method, 0) + rank

        for method, score in scores.items():
            if score is not None:
                score_sums[method] = score_sums.get(method, 0.0) + _safe_float(score)
                score_counts[method] = score_counts.get(method, 0) + 1

    top1 = shown[0]
    top1_scores = top1.get("scores", {}) or {}
    top1_ranks = top1.get("ranks", {}) or {}

    lines = [
        "### Statistics summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Returned results | {len(results)} |",
        f"| Displayed in diagnostics | {len(shown)} |",
        f"| Active retrievers | {', '.join([r.upper() for r in retrievers])} |",
        f"| Fusion method | {fusion_method.upper()} |",
        f"| Reranker | {reranker.upper()} |",
        f"| Candidate pool per retriever | {candidate_k} |",
        "",
        "### Top-1 explanation",
        "",
        f"**Top result:** `{top1.get('title', '')}`  ",
        f"**Artist:** `{top1.get('artist_name', '')}`  ",
        f"**Final score:** `{_safe_float(top1.get('score')):.4f}`",
        "",
    ]

    if top1_scores:
        lines.append("**Top-1 method scores:**")
        for method, score in sorted(top1_scores.items()):
            if score is not None:
                lines.append(f"- **{method.upper()} score:** `{_safe_float(score):.4f}`")

    if top1_ranks:
        lines.append("")
        lines.append("**Top-1 method ranks:**")
        for method, rank in sorted(top1_ranks.items()):
            lines.append(f"- **{method.upper()} rank:** `{rank}`")

    lines.append("")
    lines.append("### Method contribution in Top 10")
    lines.append("")
    lines.append("| Method | Appears in Top 10 | Avg rank | Avg score |")
    lines.append("|---|---:|---:|---:|")

    for method in sorted(method_counts.keys()):
        count = method_counts[method]
        avg_rank = rank_sums.get(method, 0) / count if count else 0
        avg_score = (
            score_sums.get(method, 0.0) / score_counts.get(method, 1)
            if score_counts.get(method, 0) > 0
            else 0.0
        )

        lines.append(
            f"| {method.upper()} | {count}/10 | {avg_rank:.2f} | {avg_score:.4f} |"
        )

    lines.append("")
    lines.append(
        "<div class='small-note'>"
        "Fusion='none' is valid only for one retriever, or when a reranker such as ELIP creates the final order. "
        "With multiple retrievers and no reranker, use RRF."
        "</div>"
    )

    return "\n".join(lines)


def _empty_outputs(message):
    return (
        [],
        [],
        pd.DataFrame(),
        None,
        None,
        None,
        message,
        ""
    )


def search(
    query,
    artist,
    retrievers,
    top_k,
    candidate_k,
    fusion_method,
    reranker,
    clip_threshold,
    bm25_threshold,
    fgclip_threshold,
):
    if not retrievers:
        return _empty_outputs("Select at least one retrieval method.")

    query = query.strip()
    artist = artist.strip()

    if not query:
        empty_df = pd.DataFrame()
        return (
            [],
            [],
            empty_df,
            None,
            None,
            None,
            "Query is empty.",
            ""
        )

    # if reranker == "elip":
    #     empty_df = pd.DataFrame()
    #     return (
    #         [],
    #         [],
    #         empty_df,
    #         None,
    #         None,
    #         None,
    #         "ELIP is available in the UI, but the real ELIP model is not connected yet. Use reranker = none.",
    #         ""
    #     )

    payload = {
        "query": query,
        "artist": artist,
        "top_k": int(top_k),
        "retrievers": retrievers,
        "fusion_method": fusion_method,
        "reranker": reranker,
        "candidate_k": int(candidate_k),
        "clip_threshold": float(clip_threshold),
        "bm25_threshold": float(bm25_threshold),
        "fgclip_threshold": float(fgclip_threshold),
    }

    try:
        response = requests.post(API_URL, json=payload, timeout=120)
    except requests.exceptions.ConnectionError:
        return _empty_outputs(
            "API is not running. Start it with: `python -m uvicorn src.api:app`"
        )
    except requests.exceptions.Timeout:
        return _empty_outputs("API request timed out.")

    if response.status_code != 200:
        try:
            error_detail = response.json().get("detail", response.text)
        except Exception:
            error_detail = response.text
        return _empty_outputs(f"API error: {response.status_code}\n\n{error_detail}")

    data = response.json().get("results", [])

    if not data:
        return _empty_outputs("No sufficiently relevant results found. Try lower thresholds.")

    main_gallery = build_main_gallery(data)
    top10_gallery = build_top10_gallery(data)
    table = build_results_table(data)
    score_plot = build_score_plot(data)
    rank_plot = build_rank_plot(data)
    method_score_plot = build_method_score_plot(data)
    method_summary = build_method_summary(
        results=data,
        retrievers=retrievers,
        candidate_k=candidate_k,
        fusion_method=fusion_method,
        reranker=reranker,
    )

    status = f"Found {len(data)} results."

    return (
        main_gallery,
        top10_gallery,
        table,
        score_plot,
        rank_plot,
        method_score_plot,
        "",
        method_summary + f"\n\n<div class='small-note'>{status}</div>",
    )


def reset_ui():
    return (
        "",
        "",
        ["clip", "bm25", "fgclip"],
        10,
        50,
        "rrf",
        "none",
        0.0,
        0.0,
        0.0,
        [],
        [],
        pd.DataFrame(),
        None,
        None,
        None,
        "",
        ""
    )


with gr.Blocks(css=CUSTOM_CSS, title="Semantic Image Search") as demo:
    gr.Markdown("# Semantic Image Search", elem_classes=["main-title"])
    gr.Markdown(
        "Modular image retrieval with CLIP + BM25 + FG-CLIP. "
        "Ranking strategy is separated into candidate generation, fusion and optional reranking.",
        elem_classes=["subtitle"]
    )

    with gr.Column(elem_classes=["controls-card"]):
        gr.Markdown("## 1. Candidate generation")

        with gr.Row():
            query = gr.Textbox(
                label="Query",
                placeholder="Example: red dress, dog on grass, old building, blue car",
                scale=3
            )
            artist = gr.Textbox(
                label="Artist / metadata filter (optional)",
                placeholder="Exact artist name if available",
                scale=2
            )

        retrievers = gr.CheckboxGroup(
            choices=["clip", "bm25", "fgclip"],
            value=["clip", "bm25", "fgclip"],
            label="Retrievers"
        )

        gr.Markdown("## 2. Candidate combination")
        with gr.Row():
            fusion_method = gr.Radio(
                choices=["none", "rrf"],
                value="rrf",
                label="Fusion method"
            )

            reranker = gr.Radio(
                choices=["none", "elip"],
                value="none",
                label="3. Optional reranker"
            )

        gr.Markdown(
            """
            <div class='warning-box'>
            <b>Valid logic:</b><br>
            One retriever + no fusion + no reranker = valid.<br>
            Multiple retrievers + RRF + no reranker = valid.<br>
            Multiple retrievers + no fusion + ELIP = valid conceptually, but real ELIP is not connected yet.<br>
            Multiple retrievers + no fusion + no reranker = invalid.
            </div>
            """
        )

        with gr.Accordion("Advanced settings", open=False):
            with gr.Row():
                top_k = gr.Slider(
                    minimum=3,
                    maximum=20,
                    value=10,
                    step=1,
                    label="Number of returned results"
                )

                candidate_k = gr.Slider(
                    minimum=10,
                    maximum=200,
                    value=50,
                    step=10,
                    label="Candidate pool per retriever"
                )

            with gr.Row():
                clip_threshold = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.0,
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

                fgclip_threshold = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.0,
                    step=0.01,
                    label="FG-CLIP threshold"
                )

        with gr.Row():
            search_btn = gr.Button("Search", variant="primary")
            reset_btn = gr.Button("Reset")

    with gr.Column(elem_classes=["top-results-card"]):
        message = gr.Markdown("")
        gr.Markdown("## Top 3 results")
        main_gallery = gr.Gallery(
            label="Best results",
            columns=3,
            height=360,
            object_fit="contain"
        )

    with gr.Column(elem_classes=["diagnostics-card"]):
        gr.Markdown("## Diagnostics — Top 10")

        with gr.Column(elem_classes=["info-card"]):
            method_summary = gr.Markdown("")

        with gr.Tabs():
            with gr.Tab("Top 10 preview"):
                top10_gallery = gr.Gallery(
                    label="Top 10 ranking preview",
                    columns=5,
                    height=440,
                    object_fit="contain"
                )

            with gr.Tab("Result table"):
                results_table = gr.Dataframe(
                    label="Top 10 result table",
                    interactive=False,
                    wrap=True
                )

            with gr.Tab("Charts"):
                with gr.Row():
                    score_plot = gr.Plot(label="Final score chart")
                    rank_plot = gr.Plot(label="Retriever rank comparison")

                method_score_plot = gr.Plot(label="Average method score")

            with gr.Tab("Implementation notes"):
                gr.Markdown(
                    """
                    ### Current implementation

                    **Candidate generation** is done by selected retrievers: CLIP, BM25 and/or FG-CLIP.

                    **Fusion method = none** means no cross-retriever combination. It is valid only for a single retriever, or as input to a reranker.

                    **Fusion method = RRF** combines ranks from multiple retrievers without adding incompatible raw scores.

                    **Reranker = ELIP** is wired as a backend slot, but real ELIP-C inference is not connected yet. Selecting it will return a clear backend error until the checkpoint wrapper is implemented.
                    """
                )

    search_btn.click(
        fn=search,
        inputs=[
            query,
            artist,
            retrievers,
            top_k,
            candidate_k,
            fusion_method,
            reranker,
            clip_threshold,
            bm25_threshold,
            fgclip_threshold,
        ],
        outputs=[
            main_gallery,
            top10_gallery,
            results_table,
            score_plot,
            rank_plot,
            method_score_plot,
            message,
            method_summary,
        ]
    )

    reset_btn.click(
        fn=reset_ui,
        inputs=[],
        outputs=[
            query,
            artist,
            retrievers,
            top_k,
            candidate_k,
            fusion_method,
            reranker,
            clip_threshold,
            bm25_threshold,
            fgclip_threshold,
            main_gallery,
            top10_gallery,
            results_table,
            score_plot,
            rank_plot,
            method_score_plot,
            message,
            method_summary,
        ]
    )


demo.launch()
