import torch
import open_clip
from pathlib import Path

from data_loader import ImageCaptionDataset
from text_processing import TextProcessor
from image_processing import ImageProcessor
from retrieval import RetrievalEngine
from filters import MetadataFilter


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
        image_weight: float = 0.5
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = batch_size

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
            device=self.device,
            image_weight=image_weight
        )

        self.retrieval_engine = RetrievalEngine(
            model=self.model,
            text_processor=self.text_processor,
            device=self.device
        )

        self.image_embeddings = None
        self.rows = None

    def save_index(self, embeddings_path: str = "image_embeddings.pt", rows_path: str = "rows.pt"):
        if self.image_embeddings is None or self.rows is None:
            raise RuntimeError("No index to save. Call build_index() first.")

        Path(embeddings_path).parent.mkdir(parents=True, exist_ok=True)
        Path(rows_path).parent.mkdir(parents=True, exist_ok=True)

        torch.save(self.image_embeddings.cpu(), embeddings_path)
        torch.save(self.rows, rows_path)

    def load_index(self, embeddings_path: str = "image_embeddings.pt", rows_path: str = "rows.pt"):
        if not Path(embeddings_path).exists():
            raise FileNotFoundError(f"Missing embeddings file: {embeddings_path}")

        if not Path(rows_path).exists():
            raise FileNotFoundError(f"Missing rows file: {rows_path}")

        self.image_embeddings = torch.load(embeddings_path, map_location=self.device, weights_only=False)
        self.rows = torch.load(rows_path, map_location="cpu", weights_only=False)

    def build_index(self):
        print(f"Loaded {len(self.dataset)} images")
        print("Building combined image+text embeddings...")

        self.image_embeddings, self.rows = self.image_processor.build_image_embeddings(
            dataset=self.dataset,
            text_processor=self.text_processor,
            batch_size=self.batch_size
        )

        print("Done:", self.image_embeddings.shape)

    def search(self, query: str, artist: str = "", top_k: int = 5):
        if self.image_embeddings is None or self.rows is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        if artist:
            filtered_rows, filtered_embeddings = MetadataFilter.filter_by_artist(
                rows=self.rows,
                image_embeddings=self.image_embeddings,
                artist=artist
            )
            return self.retrieval_engine.search_filtered(
                query=query,
                filtered_embeddings=filtered_embeddings,
                filtered_rows=filtered_rows,
                top_k=top_k
            )

        return self.retrieval_engine.search(
            query=query,
            image_embeddings=self.image_embeddings,
            rows=self.rows,
            top_k=top_k
        )