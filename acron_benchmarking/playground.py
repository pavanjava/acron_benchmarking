import os
from dotenv import load_dotenv, find_dotenv
from qdrant_client import QdrantClient, models
from fastembed import TextEmbedding
from chonkie import Pipeline

load_dotenv(find_dotenv())

encoder_name = "sentence-transformers/all-MiniLM-L6-v2"

client = QdrantClient(url=os.environ.get("QDRANT_URL"), api_key=os.environ.get("QDRANT_API_KEY"))

# Build and execute chunking pipeline
doc = (Pipeline().fetch_from("file", path="../data/aditya_birla.md").process_with("markdown")
       .chunk_with("recursive", chunk_size=512).refine_with("overlap", context_size=100).run())


if not client.collection_exists(collection_name=os.environ.get("collection_name")):
    client.create_collection(
        collection_name=f"{os.environ.get("collection_name")}",
        vectors_config=models.VectorParams(size=client.get_embedding_size(model_name=encoder_name),
                                           distance=models.Distance.COSINE),
    )
dense_embedding_model = TextEmbedding(model_name=encoder_name)

client.upload_points(
    collection_name="movies",
    points=[
        models.PointStruct(
            id=idx,
            payload={"text": chunk},
            vector=list(dense_embedding_model.embed(chunk))
        )
        for idx, chunk in enumerate(doc.chunks)
    ],
)

