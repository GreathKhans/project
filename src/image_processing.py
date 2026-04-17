import torch


class ImageProcessor:
    def __init__(self, model, preprocess, device: str, image_weight: float = 0.7):
        self.model = model
        self.preprocess = preprocess
        self.device = device
        self.image_weight = image_weight

    def build_image_embeddings(self, dataset, text_processor, batch_size: int = 16):
        self.model.eval()

        combined_embeddings = []
        rows = []

        images_batch = []
        texts_batch = []
        items_batch = []

        with torch.no_grad():
            for i in range(len(dataset)):
                item = dataset[i]
                image_tensor = self.preprocess(item["image"])
                text = text_processor.build_text(item)

                images_batch.append(image_tensor)
                texts_batch.append(text)
                items_batch.append(item)

                if len(images_batch) == batch_size:
                    batch_embeddings = self._encode_combined_batch(images_batch, texts_batch, text_processor)
                    combined_embeddings.append(batch_embeddings.cpu())

                    for batch_item, batch_text in zip(items_batch, texts_batch):
                        rows.append({
                            "id": batch_item["id"],
                            "image_id": batch_item["image_id"],
                            "image_path": batch_item["image_path"],
                            "artist_name": batch_item["artist_name"],
                            "text": batch_text
                        })

                    images_batch = []
                    texts_batch = []
                    items_batch = []

            if images_batch:
                batch_embeddings = self._encode_combined_batch(images_batch, texts_batch, text_processor)
                combined_embeddings.append(batch_embeddings.cpu())

                for batch_item, batch_text in zip(items_batch, texts_batch):
                    rows.append({
                        "id": batch_item["id"],
                        "image_id": batch_item["image_id"],
                        "image_path": batch_item["image_path"],
                        "artist_name": batch_item["artist_name"],
                        "text": batch_text
                    })

        combined_embeddings = torch.cat(combined_embeddings, dim=0)
        return combined_embeddings, rows

    def _encode_combined_batch(self, images_batch, texts_batch, text_processor):
        batch_tensor = torch.stack(images_batch).to(self.device)

        image_emb = self.model.encode_image(batch_tensor)
        image_emb = image_emb / image_emb.norm(dim=-1, keepdim=True)

        text_emb = text_processor.encode_texts(texts_batch, self.model, self.device)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)

        combined = self.image_weight * image_emb + (1.0 - self.image_weight) * text_emb
        combined = combined / combined.norm(dim=-1, keepdim=True)

        return combined