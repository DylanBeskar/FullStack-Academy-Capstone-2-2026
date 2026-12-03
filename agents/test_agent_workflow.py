# Script which tests the AI agent workflow

from workflow import construct_graph
from state import ResolutionState
from pathlib import Path
import pandas as pd

# Set up directories to the data containing
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'

if __name__ == "__main__":

    # Load test dataframe and load samples
    df = pd.read_csv(DATA_DIR / "complaints_test.csv")

