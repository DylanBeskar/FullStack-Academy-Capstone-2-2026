# Script which tests the AI agent workflow

from workflow import construct_graph
from state import ResolutionState
from dataclasses import asdict
from pathlib import Path
import pandas as pd

# Set up directories to the data containing
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'

TEST_INDEX = 0

if __name__ == "__main__":

    # Load test dataframe and load samples
    df = pd.read_csv(DATA_DIR / "complaints_test.csv")

    # Set up the resolution state
    state = ResolutionState(
        category=df["category"][0],
        region=df["region"][0],
        supplier_id=df["supplier_id"][0],
        product_category=df["product_category"][0],
        complaint_text=df["complaint_text"][0],
        time_recieved=df["timestamp"][0]
    )

    # Create graph and process the state
    process_graph = construct_graph()
    final_state = process_graph.invoke(asdict(state))

    print(f"Context: {final_state['context']}\n\nResolution Steps: {final_state['resolution_steps']}\n\nDraft: {final_state['response']}\n\nEscalation: {final_state['escalation_status']}")

