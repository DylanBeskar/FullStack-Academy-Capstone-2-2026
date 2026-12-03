from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import streamlit as st
import pandas as pd
import sys

# Set up system to access model_training.py and get Complaint Classifier
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR / "agents"))

from workflow import construct_graph
from state import ResolutionState

def process_complaint(category, region, supplier, product_category, complaint, time):

    # Set up the resolution state
    state = ResolutionState(
        category=category,
        region=region,
        supplier_id=supplier,
        product_category=product_category,
        complaint_text=complaint,
        time_recieved=time
    )

    # Create graph and process the state
    process_graph = construct_graph()
    final_state = process_graph.invoke(asdict(state))

    return final_state

if __name__ == "__main__":

    # Set up array of complaint options
    complaint_types = [
        "Delivery Delay", 
        "Damaged Goods", 
        "Missing Items", 
        "Pricing Error",
        "Service Complaint",
        "Quality Issues",
        "Poor Communication",
        "Documentation Error"
    ]
    regions = [
        "Asia",
        "Europe",
        "North America"
    ]

    # Set up title and introduction
    st.title("Complaint Submission")
    st.write("Submit a complaint for processing by our AI agent system.")

    category = st.selectbox("Select Complaint Type: ", complaint_types)
    region = st.selectbox("Select your Region: ", regions)
    supplier_id = st.text_input("Enter the supplier Id: ")
    product = st.text_input("Enter the product: ")
    complaint = st.text_area("Describe the Issue you Currently Face: ")
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if st.button("Submit Complaint"):
        response = process_complaint(category, region, supplier_id, product, complaint, current_time)

        st.success("Request processed!")
        st.markdown(f"#### Severity: **{response['severity']}**")
        st.markdown(f"#### Escalation Status: **{response['escalation_status']}**")

        st.markdown("#### Resolution Steps: ")
        st.write(response["resolution_steps"])

        st.markdown("#### Customer Draft: ")
        st.write(response["response"])
