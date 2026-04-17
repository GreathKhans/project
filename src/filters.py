class MetadataFilter:
    @staticmethod
    def filter_by_artist(rows, image_embeddings, artist: str):
        filtered_rows = []
        filtered_embeddings = []

        for i, row in enumerate(rows):
            if artist.lower() in row["artist_name"].lower():
                filtered_rows.append(row)
                filtered_embeddings.append(image_embeddings[i].unsqueeze(0))

        if not filtered_rows:
            return [], None

        return filtered_rows, filtered_embeddings