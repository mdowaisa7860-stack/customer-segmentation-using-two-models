import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.express as px
import warnings
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
import time
import os

# Suppress scikit-learn warnings
warnings.filterwarnings('ignore')

# --- 1. Page Configuration ---
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    layout="wide"
)

# --- 2. Caching Functions for Loading Data & Models ---
@st.cache_data
def load_data():
    """
    Loads rfm_analysis_results.csv, sentiment_analysis_results.csv and cluster_viz_data.csv
    Merges RFM + sentiment into master_df and creates a simple sentiment label.
    """
    try:
        rfm_df = pd.read_csv('rfm_analysis_results.csv')
        sentiment_df = pd.read_csv('sentiment_analysis_results.csv')
        # --- FIX: Using the correct filename from your Colab script ---
        viz_df = pd.read_csv('cluster_viz_data .csv') 
    except FileNotFoundError as e:
        st.error(f"Error loading data file: {e}. Make sure all .csv files are in the app folder (especially cluster_viz_data.csv).")
        return None, None

    # (Your robust merging logic is great)
    merge_key = 'customer_id'
    if merge_key not in rfm_df.columns or merge_key not in sentiment_df.columns:
        possible_keys = ['customer_id', 'customerid', 'customer Id', 'customer']
        found = None
        for k in possible_keys:
            if k in rfm_df.columns and k in sentiment_df.columns:
                found = k
                break
        if found is None:
            st.error("Could not find a common key to merge RFM and sentiment data. Expecting 'customer_id'.")
            return None, None
        merge_key = found

    master_df = pd.merge(rfm_df, sentiment_df, on=merge_key, how='left')
    if merge_key != 'customer_id':
        master_df.rename(columns={merge_key: 'customer_id'}, inplace=True)

    # (Your sentiment label logic is great)
    def get_sentiment_label(score):
        try:
            if score > 0.05: return 'Positive'
            elif score < -0.05: return 'Negative'
            else: return 'Neutral'
        except: return 'Neutral'

    if 'avg_sentiment_score' not in master_df.columns:
        master_df['avg_sentiment_score'] = 0.0
    master_df['avg_sentiment_score'] = master_df['avg_sentiment_score'].fillna(0)
    master_df['Sentiment Label'] = master_df['avg_sentiment_score'].apply(get_sentiment_label)

    return master_df, viz_df

@st.cache_resource
def load_models():
    # (Your robust model loading is great)
    models = {}
    missing = []
    try:
        models['scaler'] = joblib.load('kmeans_scaler.joblib')
    except Exception:
        missing.append('kmeans_scaler.joblib'); models['scaler'] = None
    try:
        models['kmeans'] = joblib.load('kmeans_model.joblib')
    except Exception:
        missing.append('kmeans_model.joblib'); models['kmeans'] = None
    try:
        models['agglomerative'] = joblib.load('agglomerative_model.joblib')
    except Exception:
        missing.append('agglomerative_model.joblib'); models['agglomerative'] = None
    try:
        models['dbscan'] = joblib.load('dbscan_model.joblib')
    except Exception:
        missing.append('dbscan_model.joblib'); models['dbscan'] = None

    if missing:
        st.warning(f"Some model files were not found or failed to load: {', '.join(missing)}. "
                   "Parts of the app that need those models will be disabled.")
    return models

# --- 3. Load Data and Models ---
master_df, viz_df = load_data()
models = load_models()

if master_df is None or viz_df is None:
    st.error("A required data file was not found (master_df or viz_df). The app cannot continue.")
    st.stop()

# --- Prepare cluster -> segment mapping ---
# --- UPDATED: Based on your final Colab analysis (source 787-789) ---
cluster_names = {
    0: "Occasional / Low-Value",  # 106 spend
    1: "Champions / High-Value",  # 1667 spend
    2: "Potential Loyalists",     # 218 spend, 2.4 items
    3: "At Risk / Mid-Value"      # 496 spend
}
recommendations = {
    "Champions / High-Value": "Reward with loyalty benefits, early access, and VIP offers.",
    "Potential Loyalists": "Encourage second purchase with targeted discounts and personalized recommendations (e.g., bundles).",
    "Occasional / Low-Value": "Promote awareness with ads and first-purchase coupons.",
    "At Risk / Mid-Value": "Send win-back emails and special reactivation discounts."
}

# (Your logic here is great)
if 'segment_name' not in viz_df.columns and 'kmeans_label' in viz_df.columns:
    viz_df['segment_name'] = viz_df['kmeans_label'].map(cluster_names)
if 'recommendation' not in viz_df.columns and 'segment_name' in viz_df.columns:
    viz_df['recommendation'] = viz_df['segment_name'].map(recommendations)

# --- 4. Sidebar Filters ---
st.sidebar.header("Interactive Filters")
# (No changes needed in this section)
st.sidebar.subheader("Search by Customer")
customer_search = st.sidebar.text_input("Enter Customer ID (or part of one)")
st.sidebar.subheader("Filter by Spend (Income Proxy)")
if 'Monetary' not in master_df.columns:
    st.sidebar.warning("'Monetary' column missing. Using 'total_spend' if available.")
    if 'total_spend' in master_df.columns:
        master_df['Monetary'] = master_df['total_spend']
    else:
        master_df['Monetary'] = 0
min_spend = int(master_df['Monetary'].min())
max_spend = int(master_df['Monetary'].max())
selected_spend = st.sidebar.slider("Select Total Spend Range", min_spend, max_spend, (min_spend, max_spend))
st.sidebar.subheader("Filter by RFM Segment")
if 'Segment' not in master_df.columns:
    master_df['Segment'] = 'Unlabeled'
segment_list = ['All'] + sorted(master_df['Segment'].unique())
selected_segment = st.sidebar.selectbox("Select RFM Segment", segment_list)
st.sidebar.subheader("Filter by Sentiment Label")
sentiment_list = ['All'] + sorted(master_df['Sentiment Label'].unique())
selected_sentiment = st.sidebar.selectbox("Select Sentiment Label", sentiment_list)

# --- Apply all filters ---
# (No changes needed in this section)
filtered_df = master_df.copy()
if customer_search:
    filtered_df['customer_id'] = filtered_df['customer_id'].astype(str)
    filtered_df = filtered_df[filtered_df['customer_id'].str.contains(customer_search, case=False, na=False)]
filtered_df = filtered_df[
    (filtered_df['Monetary'] >= selected_spend[0]) &
    (filtered_df['Monetary'] <= selected_spend[1])
]
if selected_segment != 'All':
    filtered_df = filtered_df[filtered_df['Segment'] == selected_segment]
if selected_sentiment != 'All':
    filtered_df = filtered_df[filtered_df['Sentiment Label'] == selected_sentiment]

# --- 5. Main Page Layout ---
st.title("🚀 Customer Segmentation Dashboard")

# --- NEW: Added the 4th Tab ---
tab1, tab2, tab3, tab4 = st.tabs([
    "RFM & Sentiment Explorer",
    "K-Means Live Predictor",
    "Clustering Model Comparison (3D)",
    "Cluster Visualizer (2D)"
])

# --- Tab 1: RFM & Sentiment Explorer ---
with tab1:
    # (No changes needed in this section)
    st.header("Filtered Customer View")
    st.write(f"Displaying **{len(filtered_df)}** of **{len(master_df)}** customers based on filters.")
    st.dataframe(filtered_df)
    st.subheader("Distributions (Filtered)")
    col1, col2 = st.columns(2)
    with col1:
        if 'Segment' in filtered_df.columns:
            st.bar_chart(filtered_df['Segment'].value_counts())
        else:
            st.write("No 'Segment' column available to plot.")
    with col2:
        st.bar_chart(filtered_df['Sentiment Label'].value_counts())
    if 'segment_name' in viz_df.columns and 'recommendation' in viz_df.columns:
        st.subheader("Sample Segment Recommendations")
        sample_recs = viz_df[['customer_id', 'segment_name', 'recommendation']].head(10)
        st.dataframe(sample_recs)
    else:
        st.info("Visualization file doesn't include 'segment_name' or 'recommendation'.")

# --- Tab 2: K-Means Live Predictor ---
with tab2:
    # (No changes needed in this section)
    st.header("Predict a New Customer's K-Means Cluster")
    st.write("This predicts using the original K-Means model trained on your dataset.")
    col1, col2, col3 = st.columns(3)
    with col1:
        total_spend = st.number_input("Total Spend ($)", min_value=0.0, value=150.0, format="%.2f")
    with col2:
        total_orders = st.number_input("Total Orders (Frequency)", min_value=1, step=1, value=2)
    with col3:
        avg_items = st.number_input("Avg. Items per Order", min_value=1.0, value=1.5, format="%.2f")
    if st.button("Predict Cluster"):
        if models is None or models.get('scaler') is None or models.get('kmeans') is None:
            st.error("Scaler or KMeans model not loaded. Please ensure 'kmeans_scaler.joblib' and 'kmeans_model.joblib' are present.")
        else:
            customer_data = pd.DataFrame([[total_spend, total_orders, avg_items]],
                                         columns=['total_spend', 'total_orders', 'avg_items_per_order'])
            try:
                scaled_data = models['scaler'].transform(customer_data)
                prediction = models['kmeans'].predict(scaled_data)
                cluster_id = int(prediction[0])
                segment_name = cluster_names.get(cluster_id, f"Cluster {cluster_id}")
                action = recommendations.get(segment_name, "No recommendation available for this cluster.")
                st.success(f"This customer belongs to **Cluster {cluster_id}**")
                st.write(f"**Segment:** {segment_name}")
                st.info(f"💡 Recommended Action: {action}")
            except Exception as e:
                st.error(f"Prediction failed: {e}")

# --- Tab 3: Model Comparison (3D) ---
with tab3:
    st.header("Comparing Clustering Models")
    st.write("This tab compares our three models, all trained on the same 15,000-customer sample for a fair comparison.")
    st.info("The **Silhouette Score** measures how well-separated clusters are (higher is better, from -1 to 1).")

    # --- UPDATED: Using the final scores from your Colab notebook (source 782) ---
    kmeans_score = 0.7265
    agglomerative_score = 0.7773
    dbscan_score = 0.7158
    # --- UPDATED: Using the final DBSCAN results from your Colab notebook (source 781) ---
    dbscan_clusters = 6
    dbscan_outliers = 54

    score_data = {
        'Metric': ['Silhouette Score', 'Clusters Found', 'Outliers Found'],
        'K-Means': [f"{kmeans_score:.4f}", str(4), str(0)],
        'Agglomerative': [f"{agglomerative_score:.4f}", str(4), str(0)],
        'DBSCAN': [f"{dbscan_score:.4f}", str(dbscan_clusters), str(dbscan_outliers)]
    }
    score_df = pd.DataFrame(score_data).set_index('Metric')
    st.subheader("Performance Metrics")
    st.table(score_df)

    # --- 3D VISUALIZATION SECTION ---
    st.subheader("3D Cluster Visualization")
    # (No changes needed in this section)
    model_to_viz_3d = st.selectbox(
        "Select model to visualize:",
        ("K-Means", "Agglomerative", "DBSCAN"),
        key="3d_select" # Added key
    )
    if model_to_viz_3d == "K-Means":
        color_column = "kmeans_label" if "kmeans_label" in viz_df.columns else None
    elif model_to_viz_3d == "Agglomerative":
        color_column = "agglomerative_label" if "agglomerative_label" in viz_df.columns else None
    else:
        color_column = "dbscan_label" if "dbscan_label" in viz_df.columns else None
    if color_column is None:
        st.warning(f"The selected model's label column was not found in cluster_viz_data.csv.")
    else:
        x_col = "total_spend" if "total_spend" in viz_df.columns else "Monetary"
        y_col = "total_orders" if "total_orders" in viz_df.columns else viz_df.columns[1]
        z_col = "avg_items_per_order" if "avg_items_per_order" in viz_df.columns else viz_df.columns[2]
        viz_df[color_column] = viz_df[color_column].astype(str) # For discrete colors
        fig_3d = px.scatter_3d(
            viz_df,
            x=x_col, y=y_col, z=z_col,
            color=color_column,
            title=f"3D View of {model_to_viz_3d} Clusters",
            hover_data=['customer_id']
        )
        fig_3d.update_traces(marker=dict(size=3), selector=dict(mode='markers'))
        st.plotly_chart(fig_3d, use_container_width=True)

    # --- UPDATED: Analysis based on new scores ---
    st.subheader("Analysis & Conclusion")
    st.markdown(f"""
    * **Agglomerative Clustering** achieved the highest Silhouette Score (**{agglomerative_score:.4f}**). This indicates its hierarchical approach created the most dense and well-separated clusters for this dataset.
    * **K-Means** was a very close second (**{kmeans_score:.4f}**), showing it is also a highly effective and computationally cheaper alternative.
    * **DBSCAN** had a strong score (**{dbscan_score:.4f}**) and provided a unique insight by automatically identifying **{dbscan_clusters}** natural clusters and **{dbscan_outliers}** anomalous customers (outliers).
    """)

# --- NEW: TAB 4 for 2D PCA PLOT ---
with tab4:
    st.header("2D Cluster Visualizer (using PCA)")
    st.write("This plot 'squashes' our 3 features (`total_spend`, `total_orders`, `avg_items_per_order`) into 2 dimensions (PCA1, PCA2) to help visualize the cluster separations.")

    # Check if PCA columns exist (they were created in your Colab notebook, source 784-785)
    if 'pca1' not in viz_df.columns or 'pca2' not in viz_df.columns:
        st.error("PCA columns ('pca1', 'pca2') not found in 'cluster_viz_data.csv'. "
                 "Please re-run the final Colab notebook step (source 783-791) to generate them.")
    else:
        model_to_viz_2d = st.selectbox(
            "Select model to visualize in 2D:",
            ("K-Means", "Agglomerative", "DBSCAN"),
            key="2d_select" # A unique key
        )

        if model_to_viz_2d == "K-Means": color_col_2d = "kmeans_label"
        elif model_to_viz_2d == "Agglomerative": color_col_2d = "agglomerative_label"
        else: color_col_2d = "dbscan_label"
        
        # Ensure label column is a string for discrete colors
        viz_df[color_col_2d] = viz_df[color_col_2d].astype(str)

        # Create the 2D scatter plot
        fig_2d = px.scatter(
            viz_df,
            x="pca1",
            y="pca2",
            color=color_col_2d,
            title=f"2D PCA View of {model_to_viz_2d} Clusters",
            hover_data=['customer_id', 'total_spend', 'total_orders', 'segment_name'],
        )
        fig_2d.update_traces(marker=dict(size=5), selector=dict(mode='markers'))
        st.plotly_chart(fig_2d, use_container_width=True)