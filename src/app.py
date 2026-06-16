import torch
import open_clip
from pathlib import Path

from src.data_loader import ImageCaptionDataset
from src.text_processing import TextProcessor
from src.image_processing import ImageProcessor
from src.Clip_retrieval import RetrievalEngine
from src.bm25_retrieval import BM25RetrievalEngine
from src.fgclip_retrieval import FGCLIPRetrievalEngine
from src.fusion import reciprocal_rank_fusion
from src.elip_reranker import ELIPReranker
from src.filters import MetadataFilter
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
        pretrained: str = "openai",
        enable_fgclip: bool = True,
        fgclip_model_name: str = "qihoo360/fg-clip-base",
        enable_elip: bool = True,
        elip_checkpoint_path: str | None = None
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = batch_size
        self.use_description = use_description
        self.enable_fgclip = enable_fgclip
        self.enable_elip = enable_elip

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

        self.fgclip_engine = None
        self.fgclip_embeddings = None

        if self.enable_fgclip:
            print("Loading FG-CLIP model...")
            self.fgclip_engine = FGCLIPRetrievalEngine(
                model_name=fgclip_model_name,
                device=self.device
            )

        self.image_embeddings = None
        self.rows = None

        self.query_expander = DatasetQueryExpansion(captions_csv)

        self.elip_reranker = ELIPReranker(
            enabled=enable_elip,
            checkpoint_path=elip_checkpoint_path
        )

    def is_valid_query(self, query: str) -> bool:
        query = query.strip().lower()

        if len(query) < 2:
            return False

        if query.isdigit():
            return False

        if len(set(query)) == 1:
            return False

        spam_patterns = ["asdf", "qwer", "zxcv", "hjkl"]
        if any(p in query for p in spam_patterns):
            return False

        if sum(c.isalpha() for c in query) < 2:
            return False

        return True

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
        bm25_dir: str = "bm25_index",
        fgclip_embeddings_path: str = "fgclip_image_embeddings.pt"
    ):
        if self.image_embeddings is None or self.rows is None:
            raise RuntimeError("No index to save. Call build_index() first.")

        Path(embeddings_path).parent.mkdir(parents=True, exist_ok=True)
        Path(rows_path).parent.mkdir(parents=True, exist_ok=True)
        Path(bm25_dir).mkdir(parents=True, exist_ok=True)
        Path(fgclip_embeddings_path).parent.mkdir(parents=True, exist_ok=True)

        torch.save(self.image_embeddings.cpu(), embeddings_path)
        torch.save(self.rows, rows_path)
        self.bm25_engine.save(bm25_dir)

        if self.enable_fgclip and self.fgclip_embeddings is not None:
            torch.save(self.fgclip_embeddings.cpu(), fgclip_embeddings_path)

    def load_index(
        self,
        embeddings_path: str = "image_embeddings.pt",
        rows_path: str = "rows.pt",
        bm25_dir: str = "bm25_index",
        fgclip_embeddings_path: str = "fgclip_image_embeddings.pt"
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

        if self.enable_fgclip:
            if not Path(fgclip_embeddings_path).exists():
                raise FileNotFoundError(
                    f"Missing FG-CLIP embeddings file: {fgclip_embeddings_path}"
                )

            self.fgclip_embeddings = torch.load(
                fgclip_embeddings_path,
                map_location=self.device,
                weights_only=False
            )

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

        if self.enable_fgclip and self.fgclip_engine is not None:
            print("Building FG-CLIP image embeddings...")
            self.fgclip_embeddings = self.fgclip_engine.build_image_embeddings(
                rows=self.rows,
                batch_size=max(1, self.batch_size // 2)
            )
            print("FG-CLIP index done:", self.fgclip_embeddings.shape)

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

        # if not self.is_confident_clip_result(results):
        #     return []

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

    def search_fgclip(self, query: str, artist: str = "", top_k: int = 5):
        if not self.enable_fgclip or self.fgclip_engine is None:
            raise RuntimeError("FG-CLIP is not enabled.")

        if self.fgclip_embeddings is None or self.rows is None:
            raise RuntimeError("FG-CLIP index not built. Call build_index() first.")

        if artist:
            filtered_rows, filtered_embeddings = MetadataFilter.filter_by_artist(
                rows=self.rows,
                image_embeddings=self.fgclip_embeddings,
                artist=artist
            )

            results = self.fgclip_engine.search_filtered(
                query=query,
                filtered_embeddings=filtered_embeddings,
                filtered_rows=filtered_rows,
                top_k=top_k
            )
        else:
            results = self.fgclip_engine.search(
                query=query,
                image_embeddings=self.fgclip_embeddings,
                rows=self.rows,
                top_k=top_k
            )

        return results

    def _annotate_source_results(self, source_name: str, results: list):
        annotated = []

        for rank, item in enumerate(results, start=1):
            row = dict(item)
            row["rank"] = rank
            row["source"] = source_name
            row["fusion_method"] = "none"
            row["reranker"] = "none"
            row[f"{source_name}_rank"] = rank
            row[f"{source_name}_score"] = row.get("score")
            row["ranks"] = {source_name: rank}
            row["scores"] = {source_name: row.get("score")}
            annotated.append(row)

        return annotated

    def _union_rankings(self, rankings: dict, top_k: int):
        """
        Combines candidate lists without fusion scoring.
        This is only valid as input to a reranker such as ELIP.
        It is not returned directly when multiple retrievers are selected.
        """
        payloads = {}
        rank_sources = {}
        score_sources = {}
        best_rank = {}

        for source_name, results in rankings.items():
            for rank, item in enumerate(results, start=1):
                doc_id = item["image_id"]

                if doc_id not in payloads:
                    payloads[doc_id] = dict(item)
                    rank_sources[doc_id] = {}
                    score_sources[doc_id] = {}
                    best_rank[doc_id] = rank
                else:
                    best_rank[doc_id] = min(best_rank[doc_id], rank)

                rank_sources[doc_id][source_name] = rank
                score_sources[doc_id][source_name] = item.get("score")

        union = []
        for doc_id, item in payloads.items():
            row = dict(item)
            row["rank"] = best_rank[doc_id]
            row["source"] = "union"
            row["fusion_method"] = "none"
            row["reranker"] = "none"
            row["ranks"] = dict(rank_sources[doc_id])
            row["scores"] = dict(score_sources[doc_id])
            row["union_score"] = 1.0 / best_rank[doc_id]
            row["score"] = row["union_score"]

            for source_name, rank in rank_sources[doc_id].items():
                row[f"{source_name}_rank"] = rank
                row[f"{source_name}_score"] = score_sources[doc_id].get(source_name)

            union.append(row)

        union.sort(key=lambda x: (x["rank"], -x.get("union_score", 0.0)))

        for i, row in enumerate(union, start=1):
            row["rank"] = i

        return union[:top_k]

    def search_multi(
        self,
        query: str,
        artist: str = "",
        top_k: int = 5,
        retrievers: list[str] | None = None,
        candidate_k: int = 50,
        rrf_k: int = 60,
        clip_threshold: float = 0.0,
        bm25_threshold: float = 0.0,
        fgclip_threshold: float = 0.0,
        fusion_method: str = "rrf",
        reranker: str = "none"
    ):
        if not self.is_valid_query(query):
            return []

        if retrievers is None:
            retrievers = ["clip", "bm25"]

        retrievers = [r.lower().strip() for r in retrievers if r]
        fusion_method = fusion_method.lower().strip()
        reranker = reranker.lower().strip()

        valid_retrievers = {"clip", "bm25", "fgclip"}
        valid_fusion_methods = {"none", "rrf"}
        valid_rerankers = {"none", "elip"}

        retrievers = [r for r in retrievers if r in valid_retrievers]

        if fusion_method not in valid_fusion_methods:
            raise ValueError(f"Unsupported fusion method: {fusion_method}")

        if reranker not in valid_rerankers:
            raise ValueError(f"Unsupported reranker: {reranker}")

        if not retrievers:
            return []

        if len(retrievers) > 1 and fusion_method == "none" and reranker == "none":
            raise ValueError(
                "Invalid configuration: multiple retrievers with fusion='none' and reranker='none' "
                "do not define one final ranking. Use fusion='rrf' or reranker='elip'."
            )

        expanded_query = self.query_expander.expand(query)
        rankings = {}

        if "clip" in retrievers:
            clip_results = self.search_clip(
                query=expanded_query,
                artist=artist,
                top_k=candidate_k
            )

            for r in clip_results:
                r["raw_clip_score"] = r["score"]
                r["clip_score"] = (r["score"] + 1.0) / 2.0
                r["score"] = r["clip_score"]

            clip_results = [
                r for r in clip_results
                if r["clip_score"] >= clip_threshold
            ]

            rankings["clip"] = clip_results

        if "bm25" in retrievers:
            bm25_results = self.search_bm25(
                query=expanded_query,
                artist=artist,
                top_k=candidate_k
            )

            bm25_results = [
                r for r in bm25_results
                if r["score"] >= bm25_threshold
            ]

            rankings["bm25"] = bm25_results

        if "fgclip" in retrievers:
            fgclip_results = self.search_fgclip(
                query=expanded_query,
                artist=artist,
                top_k=candidate_k
            )

            fgclip_results = [
                r for r in fgclip_results
                if r["fgclip_score"] >= fgclip_threshold
            ]

            rankings["fgclip"] = fgclip_results

        rankings = {
            name: results
            for name, results in rankings.items()
            if results
        }

        if not rankings:
            return []

        candidate_output_k = max(candidate_k, top_k) if reranker != "none" else top_k

        if len(rankings) == 1:
            source_name, results = next(iter(rankings.items()))
            final_candidates = self._annotate_source_results(
                source_name,
                results[:candidate_output_k]
            )
        elif fusion_method == "rrf":
            final_candidates = reciprocal_rank_fusion(
                rankings=rankings,
                id_key="image_id",
                top_k=candidate_output_k,
                k=rrf_k
            )
            for row in final_candidates:
                row["fusion_method"] = "rrf"
                row["reranker"] = "none"
        else:
            final_candidates = self._union_rankings(
                rankings=rankings,
                top_k=candidate_output_k
            )

        if reranker == "elip":
            reranked = self.elip_reranker.rerank(
                query=expanded_query,
                candidates=final_candidates,
                top_k=top_k
            )

            for row in reranked:
                row["reranker"] = "elip"
                row["score"] = row.get("elip_score", row.get("score", 0.0))

                scores = row.get("scores", {}) or {}
                scores["elip"] = row.get("elip_score")
                row["scores"] = scores

            return reranked[:top_k]
        return final_candidates[:top_k]
    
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
        mode = mode.lower().strip()

        if mode == "clip":
            retrievers = ["clip"]
            candidate_k = clip_k
        elif mode == "bm25":
            retrievers = ["bm25"]
            candidate_k = bm25_k
        else:
            retrievers = ["clip", "bm25"]
            candidate_k = max(clip_k, bm25_k)

        return self.search_multi(
            query=query,
            artist=artist,
            top_k=top_k,
            retrievers=retrievers,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            clip_threshold=clip_threshold,
            bm25_threshold=bm25_threshold,
            fusion_method="rrf",
            reranker="none"
        )