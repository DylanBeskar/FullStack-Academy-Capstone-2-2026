from pathlib import Path
import plotly.io as pio
import streamlit as st
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
GRAPH_DIR = BASE_DIR / "graphs"

GRAPHS = {
    "category": GRAPH_DIR / "category_distribution.json",
    "severity": GRAPH_DIR / "severity_distribution.json",
    "region": GRAPH_DIR / "region_plot.json",
    "channel": GRAPH_DIR / "channel_plot.json"
}

def load_graphs(filename):
    return pio.read_json(filename)

if __name__ == "__main__":

    # Set titel
    st.title("Exploratory Data Analysis Report")

    # Set up the tabs of the analysis
    tab1, tab2 = st.tabs(["Distribution Analysis", "Plot Analysis"])

    # Set up tab #1 with the feature distirbution graphs
    with tab1:
        st.subheader("Feature Distributions")

        col1, col2 = st.columns(2)

        with col1:
            fig1 = load_graphs(GRAPHS["category"])
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            fig2 = load_graphs(GRAPHS["severity"])
            st.plotly_chart(fig2, use_container_width=True)

    with tab2:
        st.subheader("Plot Graphs")

        col3, col4 = st.columns(2)

        with col3:
            fig3 = load_graphs(GRAPHS["region"])
            st.plotly_chart(fig3, use_container_width=True)

        with col4:
            fig4 = load_graphs(GRAPHS["channel"])
            st.plotly_chart(fig4, use_container_width=True)


    
    