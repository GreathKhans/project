import torch
import open_clip
from pathlib import Path

from src.data_loader import ImageCaptionDataset
from src.text_processing import TextProcessor
from src.image_processing import ImageProcessor
from src.Clip_retrieval import RetrievalEngine
from src.bm25_retrieval import BM25RetrievalEngine
from src.fusion import reciprocal_rank_fusion
from src.filters import MetadataFilter

# ✅ ADDED (STEP 1: query expansion)
from src.dataset_query_expansion import DatasetQueryExpansion


class SemanticImageSearchApp:
    def __init__(
        self,
        images_dir: str,
        captions_csv: str,
        max_images: int = 200,
        use_description: bool = True,
        batch_size: int = 16,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai"
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = batch_size
        self.use_description = use_description

        self.dataset = ImageCaptionDataset(
            images_dir=images_dir,
            captions_csv=captions_csv,
            max_images=max_images,
            use_description=use_description,
            verify_images=False
        )

        self.model, self.preprocess, _ = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)

        self.model = self.model.to(self.device)
        self.model.eval()

        self.text_processor = TextProcessor(
            tokenizer=self.tokenizer,
            use_description=use_description
        )

        self.image_processor = ImageProcessor(
            model=self.model,
            preprocess=self.preprocess,
            device=self.device
        )

        self.retrieval_engine = RetrievalEngine(
            model=self.model,
            text_processor=self.text_processor,
            device=self.device
        )

        self.bm25_engine = BM25RetrievalEngine(
            text_processor=self.text_processor
        )

        self.image_embeddings = None
        self.rows = None

        # ✅ ADDED (STEP 1: dataset-based query expansion)
        self.query_expander = DatasetQueryExpansion(captions_csv)

    # =========================
    # ✅ STEP 2 UPGRADED: QUERY VALIDATION
    # =========================
    def is_valid_query(self, query: str) -> bool:
        query = query.strip().lower()

        if len(query) < 2:
            return False

        if query.isdigit():
            return False

        # reject repeated spam like "zzzz"
        if len(set(query)) == 1:
            return False

        # reject keyboard spam patterns like "asdfgh", "qwerty"
        spam_patterns = ["asdf", "qwer", "zxcv", "hjkl"]
        if any(p in query for p in spam_patterns):
            return False

        if sum(c.isalpha() for c in query) < 2:
            return False

        return True

    # =========================
    # NEW: CLIP CONFIDENCE CHECK
    # =========================
    def is_confident_clip_result(self, results, top_k=5, threshold=0.2) -> bool:
        if not results:
            return False

        top1 = results[0]["score"]
        avg_topk = sum(r["score"] for r in results[:top_k]) / min(top_k, len(results))

        if top1 < threshold and avg_topk < threshold:
            return False

        return True

    def save_index(
        self,
        embeddings_path: str = "image_embeddings.pt",
        rows_path: str = "rows.pt",
        bm25_dir: str = "bm25_index"
    ):
        if self.image_embeddings is None or self.rows is None:
            raise RuntimeError("No index to save. Call build_index() first.")

        Path(embeddings_path).parent.mkdir(parents=True, exist_ok=True)
        Path(rows_path).parent.mkdir(parents=True, exist_ok=True)
        Path(bm25_dir).mkdir(parents=True, exist_ok=True)

        torch.save(self.image_embeddings.cpu(), embeddings_path)
        torch.save(self.rows, rows_path)
        self.bm25_engine.save(bm25_dir)

    def load_index(
        self,
        embeddings_path: str = "image_embeddings.pt",
        rows_path: str = "rows.pt",
        bm25_dir: str = "bm25_index"
    ):
        if not Path(embeddings_path).exists():
            raise FileNotFoundError(f"Missing embeddings file: {embeddings_path}")

        if not Path(rows_path).exists():
            raise FileNotFoundError(f"Missing rows file: {rows_path}")

        self.image_embeddings = torch.load(
            embeddings_path,
            map_location=self.device,
            weights_only=False
        )
        self.rows = torch.load(
            rows_path,
            map_location="cpu",
            weights_only=False
        )

        self.bm25_engine.load(bm25_dir)

    def build_index(self):
        print(f"Loaded {len(self.dataset)} images")
        print("Building CLIP image embeddings...")

        self.image_embeddings, self.rows = self.image_processor.build_image_embeddings(
            dataset=self.dataset,
            text_processor=self.text_processor,
            batch_size=self.batch_size
        )

        print("CLIP index done:", self.image_embeddings.shape)
        print("Building BM25 index...")

        self.bm25_engine.build_index(self.rows)

        print("BM25 index done.")

    def search_clip(self, query: str, artist: str = "", top_k: int = 5):
        if self.image_embeddings is None or self.rows is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        if artist:
            filtered_rows, filtered_embeddings = MetadataFilter.filter_by_artist(
                rows=self.rows,
                image_embeddings=self.image_embeddings,
                artist=artist
            )

            results = self.retrieval_engine.search_filtered(
                query=query,
                filtered_embeddings=filtered_embeddings,
                filtered_rows=filtered_rows,
                top_k=top_k
            )
        else:
            results = self.retrieval_engine.search(
                query=query,
                image_embeddings=self.image_embeddings,
                rows=self.rows,
                top_k=top_k
            )

        # =========================
        # STEP 2: CONFIDENCE CHECK (UPGRADED)
        # =========================
        if not self.is_confident_clip_result(results):
            return []

        return results

    def search_bm25(self, query: str, artist: str = "", top_k: int = 5):
        if self.rows is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        results = self.bm25_engine.search(query=query, top_k=top_k * 5)

        if artist:
            artist_lower = artist.lower().strip()
            results = [
                r for r in results
                if r["artist_name"] and r["artist_name"].lower().strip() == artist_lower
            ]

        return results[:top_k]

    def search_hybrid(
        self,
        query: str,
        artist: str = "",
        top_k: int = 5,
        clip_k: int = 50,
        bm25_k: int = 50,
        rrf_k: int = 60,
        clip_threshold: float = 0.0,
        bm25_threshold: float = 0.0,
        mode: str = "hybrid"
    ):

        # =========================
        # STEP 2: QUERY VALIDATION (UPGRADED)
        # =========================
        if not self.is_valid_query(query):
            return []

        expanded_query = self.query_expander.expand(query)

        clip_results = self.search_clip(query=expanded_query, artist=artist, top_k=clip_k)
        bm25_results = self.search_bm25(query=expanded_query, artist=artist, top_k=bm25_k)

        for r in clip_results:
            r["raw_clip_score"] = r["score"]
            r["clip_score"] = (r["score"] + 1.0) / 2.0
            r["score"] = r["clip_score"]

        clip_results = [
            r for r in clip_results
            if r["clip_score"] >= clip_threshold
        ]

        bm25_results = [
            r for r in bm25_results
            if r["score"] >= bm25_threshold
        ]

        if mode == "clip":
            return clip_results[:top_k]

        if mode == "bm25":
            return bm25_results[:top_k]

        if not clip_results:
            return []

        clip_ids = {r["image_id"] for r in clip_results}

        bm25_results = [
            r for r in bm25_results
            if r["image_id"] in clip_ids
        ]

        if not clip_results and not bm25_results:
            return []

        return reciprocal_rank_fusion(
            rankings={
                "clip": clip_results,
                "bm25": bm25_results,
            },
            id_key="image_id",
            top_k=top_k,
            k=rrf_k
        )