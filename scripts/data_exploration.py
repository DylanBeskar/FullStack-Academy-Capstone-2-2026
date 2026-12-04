# This script creates visualizations for the data after it has been processed.
# The graphs will be saved after they are created in the graph directiory, which will be used in the streamlit app

import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import os

# Get the location of the data
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'
GRAPH_DIR = BASE_DIR / "graphs"
raw_files = {"train": DATA_DIR / 'complaints_train.csv', "test": DATA_DIR / 'complaints_test.csv'}
processed_file = {"train": DATA_DIR / 'processed_complaints_train.csv', "test": DATA_DIR / 'processed_complaints_test.csv'}

if __name__ == "__main__":

    # Load dataframe
    df = pd.read_csv(processed_file["train"])

    # Create a directory for the graphs if it does not exist
    if not os.path.isdir(GRAPH_DIR):
        os.mkdir(GRAPH_DIR)

    # Create a distribution graph for categories
    category_frequency = df["category"].value_counts()
    plt.bar(category_frequency.index, category_frequency, color = "green")
    plt.xticks(rotation=45, ha='right')
    plt.title("Complaint Types")
    plt.xlabel("Category")
    plt.ylabel("Frequency")
    plt.savefig(GRAPH_DIR / "category_distribution.png")
    plt.close() 

    # Visulalize the frequency of each severity
    severity_frequency = df["priority"].value_counts()
    plt.bar(severity_frequency.index, severity_frequency, color = "red")
    plt.xticks(rotation=45, ha='right')
    plt.title("Complaint Severity")
    plt.xlabel("Severity")
    plt.ylabel("Frequency")
    plt.savefig(GRAPH_DIR / "severity_distribution.png")
    plt.close() 

    # Create a plot for the change in the number of complaints over the months
    # 3 lines will be plotted, one for each region
    regions = df["region"].value_counts().index
    data = [(df["timestamp"][df["region"] == region], region) for region in regions]
    for (region_data, region) in data:
        value = region_data.str[5:7].astype(int).value_counts().sort_index()
        plt.plot(value.index, value, label=region)

    plt.title("Complaints Per Month Split by Region")
    plt.xlabel("Month")
    plt.ylabel("Complaints")
    plt.legend()
    plt.savefig(GRAPH_DIR / "region_plot.png")
    plt.close() 
    
    # Create a plot for the change in the number of complaints over the months
     # 4 lines will be plotted, one for each channel
    channel = df["channel"].value_counts().index
    data = [(df["timestamp"][df["channel"] == channel], channel) for channel in channel]
    for (channel_data, channel) in data:
        value = channel_data.str[5:7].astype(int).value_counts().sort_index()
        plt.plot(value.index, value, label=channel)

    plt.title("Complaints Per Month Split by channel")
    plt.xlabel("Month")
    plt.ylabel("Complaints")
    plt.legend()
    plt.savefig(GRAPH_DIR / "channel_plot.png")
    plt.close() 

