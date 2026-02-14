import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans


@st.cache_data
def load_data_from_disk(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_data(uploaded_file) -> pd.DataFrame:
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    # Fallback to local file in the project folder
    return load_data_from_disk("UCI_Credit_Card.csv")


def preprocess(df: pd.DataFrame):
    df = df.copy()

    # Identify label/ID columns if present
    label_col = "default.payment.next.month" if "default.payment.next.month" in df.columns else None
    id_cols = [c for c in df.columns if c.upper() == "ID"]

    feature_cols = df.columns.tolist()
    for c in id_cols:
        if c in feature_cols:
            feature_cols.remove(c)
    if label_col and label_col in feature_cols:
        feature_cols.remove(label_col)

    X = df[feature_cols].values.astype(float)
    y = df[label_col].values.astype(int) if label_col else None

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, feature_cols, scaler, label_col, id_cols


def run_pca_kmeans(X_scaled: np.ndarray, n_pca_components: int, n_clusters: int, random_state: int):
    # Ensure valid number of components
    n_features = X_scaled.shape[1]
    n_pca_components = max(2, min(n_pca_components, n_features))

    pca = PCA(n_components=n_pca_components, random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    cluster_labels = kmeans.fit_predict(X_pca)

    return pca, X_pca, kmeans, cluster_labels


def build_cluster_summary(df: pd.DataFrame, cluster_labels, label_col: str | None, id_cols):
    result = df.copy()
    result["cluster"] = cluster_labels

    # Add 2D PCA columns for visualization if not already present
    # (They will be added by caller if needed.)

    groupby_obj = result.groupby("cluster")
    summary_dict = {
        "n_customers": groupby_obj.size(),
    }

    if "LIMIT_BAL" in result.columns:
        summary_dict["avg_limit_bal"] = groupby_obj["LIMIT_BAL"].mean()
    if "AGE" in result.columns:
        summary_dict["avg_age"] = groupby_obj["AGE"].mean()

    if label_col is not None and label_col in result.columns:
        summary_dict["default_rate"] = groupby_obj[label_col].mean()

    summary = pd.DataFrame(summary_dict)

    # Overall default rate for reference
    overall_default_rate = None
    if label_col is not None and label_col in result.columns:
        overall_default_rate = result[label_col].mean()

    return result, summary, overall_default_rate


def describe_segment(default_rate: float | None, overall_default_rate: float | None) -> str:
    if default_rate is None or overall_default_rate is None:
        return "No default label available – treat this segment based on profile only."

    # Compare cluster default rate to overall portfolio default rate
    ratio = default_rate / overall_default_rate if overall_default_rate > 0 else 1.0

    if ratio >= 1.5:
        return (
            "High‑risk segment: consider stricter credit limits, "
            "tighter approval criteria, and proactive collections/monitoring."
        )
    if ratio >= 1.1:
        return (
            "Above‑average risk: moderate limits, regular monitoring, and "
            "encourage automatic payments and financial education."
        )
    if ratio >= 0.7:
        return (
            "Average risk: maintain current strategies, offer targeted cross‑sell "
            "and retention programs."
        )
    return (
        "Low‑risk, high‑quality customers: consider loyalty benefits, limit "
        "increases, and premium product offers."
    )


def main():
    st.set_page_config(
        page_title="Credit Card Customer Risk Clustering",
        layout="wide",
    )

    st.title("Credit Card Customer Risk Clustering (PCA + K‑Means)")
    st.write(
        "This app discovers hidden segments of credit card customers using PCA for dimensionality "
        "reduction and K‑Means clustering, then highlights high‑risk groups likely to default."
    )

    # Sidebar controls
    st.sidebar.header("Configuration")
    uploaded_file = st.sidebar.file_uploader("Upload credit card CSV (optional)", type=["csv"])

    n_clusters = st.sidebar.slider("Number of clusters (K‑Means)", min_value=2, max_value=10, value=4, step=1)
    n_pca_components = st.sidebar.slider(
        "Number of PCA components for clustering",
        min_value=2,
        max_value=10,
        value=5,
        step=1,
    )
    random_state = st.sidebar.number_input("Random seed", min_value=0, max_value=10_000, value=42, step=1)

    st.sidebar.info(
        "Tip: start with 3‑6 clusters and 3‑6 PCA components. "
        "Then adjust to see if segments become clearer."
    )

    # Load data
    try:
        df = load_data(uploaded_file)
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return

    if df is None or df.empty:
        st.error("No data loaded. Check the CSV file.")
        return

    st.subheader("Raw Data Overview")
    st.write(f"**Rows:** {df.shape[0]}  |  **Columns:** {df.shape[1]}")
    st.dataframe(df.head())

    X_scaled, y, feature_cols, scaler, label_col, id_cols = preprocess(df)

    if label_col:
        overall_default_rate = df[label_col].mean()
        st.write(f"**Overall default rate:** {overall_default_rate:.2%}")
    else:
        overall_default_rate = None
        st.warning("No default label column found. Cannot compute default‑based risk for clusters.")

    if st.button("Run PCA + K‑Means Clustering"):
        with st.spinner("Running PCA and K‑Means clustering..."):
            pca, X_pca, kmeans, cluster_labels = run_pca_kmeans(
                X_scaled, n_pca_components=n_pca_components, n_clusters=n_clusters, random_state=random_state
            )

        # 2D projection for visualization
        if X_pca.shape[1] >= 2:
            pca_2d = X_pca[:, :2]
        else:
            # Fallback: compute a separate 2D PCA if we somehow have <2 components
            pca_2 = PCA(n_components=2, random_state=random_state)
            pca_2d = pca_2.fit_transform(X_scaled)

        df_vis = df.copy()
        df_vis["cluster"] = cluster_labels
        df_vis["PC1"] = pca_2d[:, 0]
        df_vis["PC2"] = pca_2d[:, 1]

        result_df, cluster_summary, overall_default_rate_calc = build_cluster_summary(
            df_vis, cluster_labels, label_col, id_cols
        )

        if overall_default_rate is None and overall_default_rate_calc is not None:
            overall_default_rate = overall_default_rate_calc

        # Identify most risky cluster(s)
        high_risk_cluster = None
        if "default_rate" in cluster_summary.columns and not cluster_summary["default_rate"].isna().all():
            high_risk_cluster = cluster_summary["default_rate"].idxmax()

        # Add qualitative description for each cluster
        descriptions = []
        for idx, row in cluster_summary.iterrows():
            default_rate = row["default_rate"] if "default_rate" in row and not pd.isna(row["default_rate"]) else None
            desc = describe_segment(default_rate, overall_default_rate)
            descriptions.append(desc)

        cluster_summary["strategy_recommendation"] = descriptions

        st.subheader("Cluster Summary")
        if high_risk_cluster is not None:
            st.markdown(
                f"**Highest‑risk cluster:** Cluster `{high_risk_cluster}` "
                f"(default rate: {cluster_summary.loc[high_risk_cluster, 'default_rate']:.2%})"
            )

        st.dataframe(cluster_summary.style.format({"default_rate": "{:.2%}", "avg_limit_bal": "{:,.0f}"}))

        # PCA explained variance
        st.subheader("PCA Explained Variance")
        evr = pca.explained_variance_ratio_
        evr_df = pd.DataFrame(
            {
                "PC": [f"PC{i+1}" for i in range(len(evr))],
                "Explained Variance Ratio": evr,
                "Cumulative": np.cumsum(evr),
            }
        )
        st.bar_chart(evr_df.set_index("PC")["Explained Variance Ratio"])
        st.line_chart(evr_df.set_index("PC")["Cumulative"])

        # 2D PCA scatter
        st.subheader("Customer Segments (2D PCA Projection)")
        try:
            import plotly.express as px

            color_col = "cluster"
            hover_cols = []
            for col in ["LIMIT_BAL", "AGE", label_col]:
                if col and col in df_vis.columns:
                    hover_cols.append(col)

            fig = px.scatter(
                df_vis,
                x="PC1",
                y="PC2",
                color=color_col,
                hover_data=hover_cols,
                title="Customers projected onto first two principal components",
            )
            st.plotly_chart(fig, use_container_width=True)
        except Exception:
            st.warning("Plotly is not installed; showing static scatter plot instead.")
            st.write(
                "Install Plotly with `pip install plotly` for interactive visualization, "
                "or add it to `requirements.txt`."
            )

        # Detailed strategies per cluster
        st.subheader("Credit Strategies by Cluster")
        for cluster_id in sorted(cluster_summary.index):
            with st.expander(f"Cluster {cluster_id}"):
                info = cluster_summary.loc[cluster_id]
                st.write("**Key metrics**")
                st.write(
                    f"- Customers: {int(info['n_customers'])}\n"
                    + (f"- Avg limit: {info['avg_limit_bal']:,.0f}\n" if "avg_limit_bal" in info else "")
                    + (f"- Avg age: {info['avg_age']:.1f}\n" if "avg_age" in info else "")
                    + (
                        f"- Default rate: {info['default_rate']:.2%}\n"
                        if "default_rate" in info and not pd.isna(info["default_rate"])
                        else ""
                    )
                )
                st.write("**Suggested strategy**")
                st.write(info["strategy_recommendation"])


if __name__ == "__main__":
    main()

