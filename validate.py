from pathlib import Path
import json
import math
import torch
import pandas as pd


def is_finite_number(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def main():
    project_root = Path(__file__).resolve().parent

    images_dir = project_root / "data" / "images"
    captions_csv = project_root / "data" / "caption.csv"
    embeddings_path = project_root / "image_embeddings.pt"
    rows_path = project_root / "rows.pt"

    print("=== DATASET VALIDATION ===")
    print("Project root:", project_root)
    print("Images dir:", images_dir)
    print("Captions CSV:", captions_csv)
    print("Embeddings:", embeddings_path)
    print("Rows:", rows_path)
    print()

    errors = []
    warnings = []

    # -------------------------
    # 1. Check files existence
    # -------------------------
    if not images_dir.exists():
        errors.append(f"Missing images directory: {images_dir}")

    if not captions_csv.exists():
        errors.append(f"Missing captions CSV: {captions_csv}")

    if not embeddings_path.exists():
        warnings.append(f"Missing embeddings index: {embeddings_path}")

    if not rows_path.exists():
        warnings.append(f"Missing rows index: {rows_path}")

    if errors:
        print("FATAL ERRORS:")
        for e in errors:
            print("-", e)
        return

    # -------------------------
    # 2. Load caption.csv
    # -------------------------
    try:
        df = pd.read_csv(captions_csv)
    except Exception as e:
        print("FATAL ERROR: could not read caption.csv")
        print(e)
        return

    print(f"CSV rows: {len(df)}")
    print(f"CSV columns: {list(df.columns)}")
    print()

    required_columns = {"id", "caption"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        errors.append(f"caption.csv missing required columns: {missing_columns}")

    if errors:
        print("FATAL ERRORS:")
        for e in errors:
            print("-", e)
        return

    # normalize basic text fields
    df["id"] = df["id"].astype(str).str.strip()
    df["caption"] = df["caption"].fillna("").astype(str).str.strip()

    if "description" in df.columns:
        df["description"] = df["description"].fillna("").astype(str).str.strip()
    else:
        df["description"] = ""

    if "artist_name" in df.columns:
        df["artist_name"] = df["artist_name"].fillna("").astype(str).str.strip()
    else:
        df["artist_name"] = ""

    # -------------------------
    # 3. Validate CSV structure
    # -------------------------
    empty_ids = (df["id"] == "").sum()
    empty_captions = (df["caption"] == "").sum()
    duplicate_ids = df["id"].duplicated().sum()

    if empty_ids > 0:
        errors.append(f"Empty IDs: {empty_ids}")

    if duplicate_ids > 0:
        errors.append(f"Duplicate IDs: {duplicate_ids}")

    if empty_captions > 0:
        warnings.append(f"Empty captions: {empty_captions}")

    # -------------------------
    # 4. Validate image paths
    # -------------------------
    def resolve_image_path(image_id: str) -> Path:
        # adjust suffixes if needed
        candidates = [
            images_dir / f"{image_id}.jpg",
            images_dir / f"{image_id}.jpeg",
            images_dir / f"{image_id}.png",
            images_dir / image_id,
        ]
        for p in candidates:
            if p.exists():
                return p
        return candidates[0]

    df["resolved_image_path"] = df["id"].apply(resolve_image_path)
    df["image_exists"] = df["resolved_image_path"].apply(lambda p: p.exists())

    missing_images = (~df["image_exists"]).sum()
    duplicate_paths = df["resolved_image_path"].astype(str).duplicated().sum()

    if missing_images > 0:
        errors.append(f"Missing image files: {missing_images}")

    if duplicate_paths > 0:
        warnings.append(f"Duplicate resolved image paths: {duplicate_paths}")

    # -------------------------
    # 5. Validate persisted rows
    # -------------------------
    rows = None
    if rows_path.exists():
        try:
            rows = torch.load(rows_path, map_location="cpu", weights_only=False)
        except Exception as e:
            errors.append(f"Could not load rows.pt: {e}")

    if rows is not None:
        if not isinstance(rows, list):
            errors.append(f"rows.pt is not a list, got: {type(rows)}")
        else:
            print(f"rows.pt records: {len(rows)}")

            required_row_keys = {"id", "caption"}
            bad_schema = 0
            row_missing_caption = 0
            row_missing_id = 0

            for row in rows:
                if not isinstance(row, dict):
                    bad_schema += 1
                    continue

                if "id" not in row or str(row["id"]).strip() == "":
                    row_missing_id += 1

                if "caption" not in row or str(row["caption"]).strip() == "":
                    row_missing_caption += 1

            if bad_schema > 0:
                errors.append(f"rows.pt invalid row objects: {bad_schema}")
            if row_missing_id > 0:
                errors.append(f"rows.pt rows with missing id: {row_missing_id}")
            if row_missing_caption > 0:
                warnings.append(f"rows.pt rows with empty caption: {row_missing_caption}")

            if len(rows) != len(df):
                warnings.append(
                    f"rows.pt length ({len(rows)}) != caption.csv length ({len(df)})"
                )

    # -------------------------
    # 6. Validate embeddings
    # -------------------------
    embeddings = None
    if embeddings_path.exists():
        try:
            embeddings = torch.load(embeddings_path, map_location="cpu" , weights_only=False)
        except Exception as e:
            errors.append(f"Could not load image_embeddings.pt: {e}")

    if embeddings is not None:
        if not isinstance(embeddings, torch.Tensor):
            errors.append(f"image_embeddings.pt is not a torch.Tensor, got: {type(embeddings)}")
        else:
            print(f"Embeddings shape: {tuple(embeddings.shape)}")

            if embeddings.ndim != 2:
                errors.append(f"Embeddings tensor must be 2D, got ndim={embeddings.ndim}")
            else:
                n, d = embeddings.shape
                if n == 0:
                    errors.append("Embeddings tensor is empty")
                if d <= 0:
                    errors.append(f"Invalid embedding dimension: {d}")

                if rows is not None and isinstance(rows, list) and n != len(rows):
                    errors.append(
                        f"Embedding count ({n}) != rows count ({len(rows)})"
                    )

                if torch.isnan(embeddings).any().item():
                    errors.append("Embeddings contain NaN")

                if torch.isinf(embeddings).any().item():
                    errors.append("Embeddings contain Inf")

                norms = torch.norm(embeddings, dim=1)
                zero_vectors = (norms == 0).sum().item()
                if zero_vectors > 0:
                    errors.append(f"Zero embedding vectors: {zero_vectors}")

    # -------------------------
    # 7. Summary
    # -------------------------
    print()
    print("=== SUMMARY ===")
    print(f"CSV records: {len(df)}")
    print(f"Empty captions: {empty_captions}")
    print(f"Duplicate IDs: {duplicate_ids}")
    print(f"Missing images: {missing_images}")

    if rows is not None and isinstance(rows, list):
        print(f"rows.pt records: {len(rows)}")

    if embeddings is not None and isinstance(embeddings, torch.Tensor):
        print(f"Embedding tensor shape: {tuple(embeddings.shape)}")

    print()
    if warnings:
        print("WARNINGS:")
        for w in warnings:
            print("-", w)
        print()

    if errors:
        print("VALIDATION RESULT: FAILED")
        for e in errors:
            print("-", e)
    else:
        print("VALIDATION RESULT: PASSED")

    print()
    print("Structured dataset:", "YES" if captions_csv.exists() and images_dir.exists() else "NO")
    print("Validated dataset:", "YES" if not errors else "NO")


if __name__ == "__main__":
    main()