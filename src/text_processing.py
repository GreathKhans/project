import torch


class TextProcessor:
    def __init__(self, tokenizer, use_description: bool = True):
        self.tokenizer = tokenizer
        self.use_description = use_description

    def build_text(self, item: dict) -> str:
        parts = [item["caption"]]

        if self.use_description and item["description"]:
            parts.append(item["description"])

        return ". ".join(part for part in parts if part).strip()

    def encode_texts(self, texts, model, device: str):
        tokens = self.tokenizer(texts).to(device)

        with torch.no_grad():
            text_emb = model.encode_text(tokens)
            text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)

        return text_emb

    def encode_query(self, query: str, model, device: str):
        return self.encode_texts([query], model, device)