# This script creates visualizations for the data after it has been processed.
# The graphs will be saved after they are created in the graph directiory, which will be used in the streamlit EDA

from pathlib import Path
import pandas as pd
import plotly.graph_objects as go  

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
    GRAPH_DIR.mkdir(exist_ok=True)

    # Create a distribution graph for categories
    category_frequency = df["category"].value_counts()
    fig = go.Figure(go.Bar(x=category_frequency.index, y=category_frequency, marker_color="green"))
    fig.update_layout(
        title="Complaint Types",
        xaxis_title="Category",
        yaxis_title="Frequency",
        width=640,
        height=480,
        margin=dict(l=80, r=32, b=77, t=58),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    fig.update_xaxes(tickangle=45)
    fig.write_json(GRAPH_DIR / "category_distribution.json")

    # Visulalize the frequency of each severity
    severity_frequency = df["priority"].value_counts()
    fig = go.Figure(go.Bar(x=severity_frequency.index, y=severity_frequency, marker_color="red"))
    fig.update_layout(
        title="Complaint Severity",
        xaxis_title="Severity",
        yaxis_title="Frequency",
        width=640,
        height=480,
        margin=dict(l=80, r=32, b=77, t=58),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    fig.update_xaxes(tickangle=45)
    fig.write_json(GRAPH_DIR / "severity_distribution.json")

    # Create a plot for the change in the number of complaints over the months
    # 3 lines will be plotted, one for each region
    regions = df["region"].value_counts().index
    data = [(df["timestamp"][df["region"] == region], region) for region in regions]
    fig = go.Figure()
    line_colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for (region_data, region) in data:
        value = region_data.str[5:7].astype(int).value_counts().sort_index()
        color = line_colors[len(fig.data) % len(line_colors)]
        fig.add_trace(
            go.Scatter(
                x=value.index,
                y=value,
                mode="lines",
                name=region,
                line=dict(color=color),
            )
        )

    # Set up graph settings and save it.
    fig.update_layout(
        title="Complaints Per Month Split by Region",
        xaxis_title="Month",
        yaxis_title="Complaints",
        width=640,
        height=480,
        margin=dict(l=80, r=32, b=77, t=58),
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(x=1, y=1, xanchor="right", yanchor="top"),
    )
    fig.write_json(GRAPH_DIR / "region_plot.json")
    
    # Create a plot for the change in the number of complaints over the months
    # 4 lines will be plotted, one for each channel
    channel = df["channel"].value_counts().index
    data = [(df["timestamp"][df["channel"] == channel], channel) for channel in channel]
    fig = go.Figure()
    line_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for (channel_data, channel) in data:
        value = channel_data.str[5:7].astype(int).value_counts().sort_index()
        color = line_colors[len(fig.data) % len(line_colors)]
        fig.add_trace(
            go.Scatter(
                x=value.index,
                y=value,
                mode="lines",
                name=channel,
                line=dict(color=color),
            )
        )

    # Set up graph settings and save it
    fig.update_layout(
        title="Complaints Per Month Split by channel",
        xaxis_title="Month",
        yaxis_title="Complaints",
        width=640,
        height=480,
        margin=dict(l=80, r=32, b=77, t=58),
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(x=1, y=1, xanchor="right", yanchor="top"),
    )
    fig.write_json(GRAPH_DIR / "channel_plot.json")

