Overview

This project implements an end-to-end Retrieval-Augmented Generation (RAG) system using Azure OpenAI (GPT-4o), text embeddings, and FAISS vector database.

The system performs semantic search over indexed documents and generates grounded AI responses using contextual retrieval.

🏗 Architecture

Document Ingestion

Text Chunking

Embedding Generation (text-embedding-ada-002)

Vector Storage using FAISS

Semantic Retrieval (Top-K similarity search)

Context-aware Prompt Construction

GPT-4o Response Generation

🛠 Tech Stack

Azure OpenAI (GPT-4o)

text-embedding-ada-002

FAISS (Vector Search)

Python

NumPy

dotenv

🚀 How to Run

Clone repository

Create virtual environment

Install dependencies:

pip install -r requirements.txt


Create .env file:

AZURE_OPENAI_ENDPOINT=your_endpoint
AZURE_OPENAI_API_KEY=your_key
AZURE_OPENAI_API_VERSION=2024-02-15-preview


Run ingestion:

python ingest.py


Run application:

python app.py

🎯 Key Features

Semantic vector search using FAISS

Context grounding to reduce hallucinations

Modular ingestion, retrieval, and generation pipeline

Enterprise-ready GenAI architecture