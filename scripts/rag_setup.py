import warnings
warnings.filterwarnings("ignore")

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
from getpass import getpass
from pathlib import Path
import json
import os

# Load variables from .env
load_dotenv()

# Get base dir
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'


if __name__ == "__main__":

    # Load data from the json
    with open(DATA_DIR / "knowledge_base.json", "r") as f:
        raw_data = json.load(f)

    # Set up the text to contain all important information for the json knowledge base
    documents = []
    for item in raw_data:
        documents.append(
            f"""Document Type: {item['doc_type']}
            Category: {item['category']}
            Content: {item['content']}
            Last updated: {item['last_updated']}"""
        )

    # Set up the open AI embeddings
    openai_embed = OpenAIEmbeddings()

    # Create FAISS Rag vector storage
    faiss_vectorstore = FAISS.from_texts(documents, openai_embed)

    # Save the faiss vectorstore
    faiss_vectorstore.save_local("rag_database")
    