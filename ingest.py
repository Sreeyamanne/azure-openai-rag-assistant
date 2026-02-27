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

# Sample documents
documents = [
    "Azure OpenAI provides enterprise AI services.",
    "RAG stands for Retrieval Augmented Generation.",
    "FAISS is used for efficient similarity search.",
    "Embeddings convert text into numerical vectors."
]

embeddings = []

for doc in documents:
    response = client.embeddings.create(
        model="text-embedding-ada-002",
        input=doc
    )
    embeddings.append(response.data[0].embedding)

embeddings = np.array(embeddings).astype("float32")

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Save index locally
faiss.write_index(index, "vector_store.index")

print("Documents indexed successfully!")
