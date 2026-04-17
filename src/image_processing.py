import torch


class ImageProcessor:
    def __init__(self, model, preprocess, device: str):
        self.model = model
        self.preprocess = preprocess
        self.device = device

    def build_image_embeddings(self, dataset, text_processor, batch_size: int = 16):
        self.model.eval()

        image_embeddings = []
        rows = []

        images_batch = []
        items_batch = []

        with torch.no_grad():
            for i in range(len(dataset)):
                item = dataset[i]
                image_tensor = self.preprocess(item["image"])

                images_batch.append(image_tensor)
                items_batch.append(item)

                if len(images_batch) == batch_size:
                    batch_embeddings = self._encode_image_batch(images_batch)
                    image_embeddings.append(batch_embeddings.cpu())

                    for batch_item in items_batch:
                        rows.append({
                            "id": batch_item["id"],
                            "image_id": batch_item["image_id"],
                            "image_path": batch_item["image_path"],
                            "artist_name": batch_item["artist_name"],
                            "caption": batch_item["caption"],
                            "description": batch_item["description"],
                            "text": text_processor.build_text(batch_item)
                        })

                    images_batch = []
                    items_batch = []

            if images_batch:
                batch_embeddings = self._encode_image_batch(images_batch)
                image_embeddings.append(batch_embeddings.cpu())

                for batch_item in items_batch:
                    rows.append({
                        "id": batch_item["id"],
                        "image_id": batch_item["image_id"],
                        "image_path": batch_item["image_path"],
                        "artist_name": batch_item["artist_name"],
                        "caption": batch_item["caption"],
                        "description": batch_item["description"],
                        "text": text_processor.build_text(batch_item)
                    })

        image_embeddings = torch.cat(image_embeddings, dim=0)
        return image_embeddings, rows

    def _encode_image_batch(self, images_batch):
        batch_tensor = torch.stack(images_batch).to(self.device)

        image_emb = self.model.encode_image(batch_tensor)
        image_emb = image_emb / image_emb.norm(dim=-1, keepdim=True)

        return image_emb