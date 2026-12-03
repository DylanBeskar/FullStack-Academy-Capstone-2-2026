from sentence_transformers import SentenceTransformer
from utils import match_classificaton
from pathlib import Path
import streamlit as st
import pandas as pd
import torch
import sys

# Set up system to access model_training.py and get Complaint Classifier
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR / "scripts"))

from model_training import ComplaintClassifier

def get_result(text):

    # Load pytorch model
    model = ComplaintClassifier(384, 512, 5, 8)
    model.load_state_dict(torch.load(BASE_DIR / "models" / "complaint_classifier.pth", weights_only=True))

    # Load encoder
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    tensor = torch.tensor(encoder.encode(text))

    category = torch.argmax(torch.functional.F.softmax(model(tensor))).item()
    return match_classificaton(category)





if __name__ == "__main__":

    st.title("Complaint Classification System")
    st.write("Enter your Complaint Below: ")
    complaint_text = st.text_input("Complaint: ")

    if st.button("Categorize Complaint"):
        category = get_result(complaint_text)

        st.success("Request Processed!")
        st.markdown(f"#### Complaint Classification: **{category}**")
    