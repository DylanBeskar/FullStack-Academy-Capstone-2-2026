from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from pathlib import Path
import streamlit as st
import os

# Load environment
load_dotenv()

# Set up base dir as always
BASE_DIR = Path(__file__).resolve().parent.parent

def retrieve_data(text, num_samples):

    # Set up openAI embeddings
    embeddings = OpenAIEmbeddings(api_key=os.environ["OPENAI_API_KEY"])

    # Set up vector store
    vector_store = FAISS.load_local(
        folder_path=BASE_DIR / "rag_database",
        embeddings=embeddings,
        allow_dangerous_deserialization=True
    )

    # Use a similarity search to find data
    context_data = vector_store.similarity_search(text, k=num_samples)
    return context_data

if __name__ == "__main__":
    st.title("RAG Knowledge Base Data Retrieval")
    st.write("Enter Request Details Below")

    num_samples = st.slider(
        "Number of Samples Retrieved",
        min_value=1,
        max_value=10,
        value=1,
        step=1
    )

    comparison_text = st.text_area("Retrieval Info: ")

    if st.button("Retrieve data"):
        data = retrieve_data(comparison_text, num_samples)

        st.success("Retrieval Successful!")
        st.markdown("### Informtion Retrieved: ")

        for i, piece in enumerate(data):
            st.write(f"Sample {1 + i}: {piece.page_content[piece.page_content.index('Content'):]}")