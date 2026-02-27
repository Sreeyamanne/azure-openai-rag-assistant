import os
import faiss
import numpy as np
from openai import AzureOpenAI
from dotenv import load_dotenv

load_dotenv()

client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
)

# Load FAISS index
index = faiss.read_index("vector_store.index")

# Same documents used in ingest
documents = [
    "Azure OpenAI provides enterprise AI services.",
    "RAG stands for Retrieval Augmented Generation.",
    "FAISS is used for efficient similarity search.",
    "Embeddings convert text into numerical vectors."
]

def search(query, top_k=2):
    response = client.embeddings.create(
        model="text-embedding-ada-002",
        input=query
    )

    query_vector = np.array([response.data[0].embedding]).astype("float32")

    distances, indices = index.search(query_vector, top_k)

    results = [documents[i] for i in indices[0]]

    return results
