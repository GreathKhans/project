from pathlib import Path
from typing import Optional
import pandas as pd
from PIL import Image


class ImageCaptionDataset:
    def __init__(
        self,
        images_dir: str,
        captions_csv: str,
        max_images: Optional[int] = None,
        use_description: bool = True,
        verify_images: bool = False
    ):
        self.images_dir = Path(images_dir)
        self.captions_csv = Path(captions_csv)
        self.max_images = max_images
        self.use_description = use_description
        self.verify_images = verify_images

        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")

        if not self.captions_csv.exists():
            raise FileNotFoundError(f"Captions CSV not found: {self.captions_csv}")

        self.df = pd.read_csv(self.captions_csv)

        required_columns = {"id", "caption"}
        missing = required_columns - set(self.df.columns)
        if missing:
            raise ValueError(f"CSV is missing columns: {missing}")

        if "description" not in self.df.columns:
            self.df["description"] = ""

        if "artist_name" not in self.df.columns:
            self.df["artist_name"] = ""

        self.df["caption"] = self.df["caption"].fillna("").astype(str).str.strip()
        self.df["description"] = self.df["description"].fillna("").astype(str).str.strip()
        self.df["artist_name"] = self.df["artist_name"].fillna("").astype(str).str.strip()

        self.df = self.df[self.df["caption"] != ""].copy().reset_index(drop=True)
        self.df = self.df.drop_duplicates(subset=["id"]).reset_index(drop=True)
        
        self.df["image_id"] = self.df["id"].astype(str) + ".jpg"
        self.df["image_path"] = self.df["image_id"].apply(lambda x: str(self.images_dir / x))

        self.df["exists"] = self.df["image_path"].apply(lambda x: Path(x).exists())
        self.df = self.df[self.df["exists"]].copy().reset_index(drop=True)

        if self.verify_images:
            self.df["valid_image"] = self.df["image_path"].apply(self._is_image_valid)
            self.df = self.df[self.df["valid_image"]].copy().reset_index(drop=True)

        if self.max_images is not None:
            if self.max_images <= 0:
                raise ValueError("max_images must be a positive integer")
            self.df = self.df.head(self.max_images).copy().reset_index(drop=True)

    def _is_image_valid(self, image_path: str) -> bool:
        try:
            with Image.open(image_path) as img:
                img.verify()
            with Image.open(image_path) as img:
                img.load()
            return True
        except Exception:
            return False

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")

        return {
            "id": row["id"],
            "image_id": row["image_id"],
            "image_path": row["image_path"],
            "caption": row["caption"],
            "description": row["description"],
            "artist_name": row["artist_name"],
            "image": image
        }

    def get_dataframe(self):
        return self.df.copy()