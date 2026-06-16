from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoTokenizer, AutoModelForCausalLM


class FGCLIPRetrievalEngine:
    def __init__(
        self,
        model_name: str = "qihoo360/fg-clip-base",
        device: str | None = None,
        image_size: int = 224,
    ):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.image_size = image_size

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True
        ).to(self.device)

        self.model.eval()

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.image_processor = AutoImageProcessor.from_pretrained(model_name)

    def _load_image(self, image_path: str):
        image = Image.open(image_path).convert("RGB")
        image = image.resize((self.image_size, self.image_size))
        return image

    @torch.no_grad()
    def encode_images(self, image_paths: list[str], batch_size: int = 8):
        all_features = []

        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start:start + batch_size]
            images = [self._load_image(path) for path in batch_paths]

            image_input = self.image_processor.preprocess(
                images,
                return_tensors="pt"
            )["pixel_values"].to(self.device)

            features = self.model.get_image_features(image_input)
            features = F.normalize(features, p=2, dim=-1)

            all_features.append(features.cpu())

        return torch.cat(all_features, dim=0)

    @torch.no_grad()
    def encode_text(self, query: str):
        tokenized = self.tokenizer(
            [query],
            max_length=77,
            padding="max_length",
            truncation=True
        )

        input_ids = torch.tensor(
            tokenized.input_ids,
            dtype=torch.long,
            device=self.device
        )

        text_features = self.model.get_text_features(
            input_ids,
            walk_short_pos=True
        )

        text_features = F.normalize(text_features, p=2, dim=-1)

        return text_features

    def build_image_embeddings(self, rows: list[dict], batch_size: int = 8):
        image_paths = [row["image_path"] for row in rows]
        return self.encode_images(image_paths, batch_size=batch_size)

    def search(
        self,
        query: str,
        image_embeddings: torch.Tensor,
        rows: list[dict],
        top_k: int = 5,
    ):
        if image_embeddings is None:
            raise RuntimeError("FG-CLIP embeddings are not built.")

        if len(rows) == 0:
            return []

        text_features = self.encode_text(query)
        image_embeddings = image_embeddings.to(self.device)

        scores = image_embeddings @ text_features.T
        scores = scores.squeeze(1)

        k = min(top_k, len(rows))
        top_scores, top_indices = torch.topk(scores, k=k)

        results = []

        for rank, idx in enumerate(top_indices.tolist(), start=1):
            raw_score = float(top_scores[rank - 1].item())
            normalized_score = (raw_score + 1.0) / 2.0

            row = dict(rows[idx])
            row["rank"] = rank
            row["score"] = normalized_score
            row["raw_fgclip_score"] = raw_score
            row["fgclip_score"] = normalized_score
            row["source"] = "fgclip"

            results.append(row)

        return results

    def search_filtered(
        self,
        query: str,
        filtered_embeddings: torch.Tensor,
        filtered_rows: list[dict],
        top_k: int = 5,
    ):
        return self.search(
            query=query,
            image_embeddings=filtered_embeddings,
            rows=filtered_rows,
            top_k=top_k,
        )