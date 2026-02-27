import os
from openai import AzureOpenAI
from dotenv import load_dotenv
from search import search

load_dotenv()

client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
)

query = input("Ask a question: ")

# Retrieve relevant docs
retrieved_docs = search(query)

context = "\n".join(retrieved_docs)

prompt = f"""
Answer the question using the context below.

Context:
{context}

Question:
{query}
"""

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "user", "content": prompt}
    ]
)

print("\nAI Answer:\n")
print(response.choices[0].message.content)
