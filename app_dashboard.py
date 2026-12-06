
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="App User Behavior Dashboard",
    page_icon="📱",
    layout="wide"
)

st.title("📱 App User Behavior Segmentation")
st.subheader("Data-Driven User Insights")

# Load 4-Cluster Results
df = pd.read_csv("App_User_Behavior_4_Cluster_Results.csv")

st.success("Dataset Loaded Successfully!")

st.write("Dataset Shape:", df.shape)
st.divider()

# User Overview
st.header("📊 User Overview")

total_users = len(df)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Users", f"{total_users:,}")
col2.metric("Cluster 0", f"{(df['Cluster'] == 0).sum():,}")
col3.metric("Cluster 1", f"{(df['Cluster'] == 1).sum():,}")
col3.metric("Cluster 2", f"{(df['Cluster'] == 2).sum():,}")
col4.metric("Cluster 3", f"{(df['Cluster'] == 3).sum():,}")

st.divider()

# Cluster Distribution
st.header("📈 User Cluster Distribution")

segment_order = [
    "Higher Crash Activity Users",
    "Newer Account Users",
    "Long Session Duration Users",
    "Long-Standing Account Users"
]

cluster_counts = df['User_Segment'].value_counts().reindex(segment_order, fill_value=0)

fig, ax = plt.subplots(figsize=(10, 5))
cluster_counts.plot(kind='bar', ax=ax)

ax.set_title("Distribution of Users Across Four Segments")
ax.set_xlabel("User Segments")
ax.set_ylabel("Number of Users")
ax.tick_params(axis='x', rotation=20)

st.pyplot(fig)
plt.close(fig)

st.dataframe(cluster_counts.rename("Number of Users"))
st.divider()

# User Segment Analysis
st.header("👥 User Segment Analysis")

segment_metrics = [
    'sessions_per_week',
    'avg_session_duration_min',
    'daily_active_minutes',
    'days_since_last_login',
    'crash_events_last_30_days',
    'account_age_days'
]

segment_data = df.groupby('User_Segment')[segment_metrics].mean().reindex(segment_order)

st.write("Average Behavior of Each User Segment")
st.dataframe(segment_data.round(2))
st.divider()

# Engagement Analysis
st.header("📊 User Engagement Analysis")

engagement_metrics = [
    'sessions_per_week',
    'daily_active_minutes',
    'avg_session_duration_min'
]

engagement_data = df.groupby('User_Segment')[engagement_metrics].mean().reindex(segment_order)

st.write("Average User Engagement by Segment")
st.dataframe(engagement_data.round(2))

fig, ax = plt.subplots(figsize=(10, 5))
engagement_data.plot(kind='bar', ax=ax)

ax.set_title("User Engagement Comparison")
ax.set_xlabel("User Segment")
ax.set_ylabel("Average Value")
ax.legend(title="Engagement Metrics")
ax.tick_params(axis='x', rotation=20)

st.pyplot(fig)
plt.close(fig)

st.divider()

# User Behavior Analysis
st.header("📱 User Behavior Analysis")

behavior_metrics = [
    'feature_clicks_per_session',
    'notifications_opened_per_week',
    'in_app_search_count',
    'pages_viewed_per_session',
    'content_downloads',
    'social_shares'
]

behavior_data = df.groupby('User_Segment')[behavior_metrics].mean().reindex(segment_order)

st.write("Average User Behavior by Segment")
st.dataframe(behavior_data.round(2))

fig, ax = plt.subplots(figsize=(11, 5))
behavior_data.plot(kind='bar', ax=ax)

ax.set_title("User Behavior Comparison")
ax.set_xlabel("User Segment")
ax.set_ylabel("Average Values")
ax.tick_params(axis='x', rotation=20)

st.pyplot(fig)
plt.close(fig)

st.divider()

# Engagement and Churn Analysis
st.header("⚠️ Engagement and Churn Analysis")

risk_metrics = [
    'engagement_score',
    'churn_risk_score',
    'rating_given'
]

risk_data = df.groupby('User_Segment')[risk_metrics].mean().reindex(segment_order)

st.write("Engagement Score, Churn Risk and Ratings")
st.dataframe(risk_data.round(3))

st.info(
    "The average engagement and churn values are very similar "
    "across the four clusters. Therefore, the segments should not "
    "be interpreted as high or low engagement groups."
)

st.divider()

# Clustering Insights
st.header("🔍 Clustering Insights")

col1, col2 = st.columns(2)

col1.metric("Number of Clusters", "4")
col2.metric("Silhouette Score", "0.0603")

st.write("""
- Cluster 0: Higher Crash Activity Users
- Cluster 1: Newer Account Users
- Cluster 2: Long Session Duration Users
- Cluster 3: Long-Standing Account Users

The silhouette score indicates weak cluster separation.
The PCA visualization also shows considerable overlap
between the four clusters.
""")

st.divider()

# Dataset Preview
st.header("📋 Dataset Preview")

st.dataframe(df.head(10))

st.divider()

# Filter Users
st.header("🔎 Filter Users by Segment")

segment_options = [
    "All Segments",
    "Higher Crash Activity Users",
    "Newer Account Users",
    "Long Session Duration Users",
    "Long-Standing Account Users"
]

selected_segment = st.selectbox(
    "Select User Segment",
    segment_options
)

if selected_segment == "All Segments":
    filtered_df = df
else:
    filtered_df = df[df['User_Segment'] == selected_segment]

st.write("Filtered User Records")
st.dataframe(filtered_df.head(10))

st.write("Total Filtered Users:", f"{len(filtered_df):,}")

st.divider()

# Project Conclusion
st.header("📝 Project Conclusion")

st.write("""
This project analyzes 50,000 app users using
Unsupervised Machine Learning.

- Dataset: 50,000 users
- Selected behavior features: 12
- Algorithm: K-Means Clustering
- Number of clusters: 4
- Silhouette Score: 0.0603
- PCA components: 2

Four descriptive user segments were identified based on
their average behavioral characteristics.

The clustering results show weak separation and considerable
overlap. The analysis provides a starting point for understanding
user behavior and improving future segmentation models.
""")
