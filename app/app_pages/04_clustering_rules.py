"""Page 4: Clustering exploration (PCA 2D & profiles) and FP-Growth Association Rules."""

import altair as alt
import pandas as pd
import streamlit as st

from app.dashboard_logic import (
    filter_association_rules,
    load_all_reports,
    load_app_config,
    load_dashboard_dataframe,
    load_rules_tables,
)
from src.config import resolve_path

cfg = load_app_config()
df = load_dashboard_dataframe()
reports = load_all_reports()
clust_report = reports["clustering"]
ar_summary = reports["association_rules"]

st.caption(
    "Khám phá cấu trúc 6 cụm âm nhạc K-Means (9 đặc trưng âm học liên tục) và bộ lọc tương tác cho "
    "các luật kết hợp FP-Growth (nhánh tổng quát và nhánh hướng tới is_hit=Hit)."
)

section = st.segmented_control(
    "Chọn phân hệ phân tích",
    options=["Phân cụm (Clustering)", "Luật kết hợp (Association Rules)"],
    default="Phân cụm (Clustering)",
    key="page4_section",
) or "Phân cụm (Clustering)"

if section == "Phân cụm (Clustering)":
    k_sel = clust_report["k_selection"]
    comp = clust_report["algorithm_comparison"]
    profiles_df = pd.DataFrame(clust_report["cluster_profiles"])

    with st.container(horizontal=True):
        st.metric("Số cụm K được chọn", str(k_sel["selected_k"]), border=True)
        st.metric("Silhouette (K=6)", f"{k_sel['selected_k_metrics']['silhouette']:.4f}", border=True)
        st.metric("Davies-Bouldin (K=6)", f"{k_sel['selected_k_metrics']['davies_bouldin']:.4f}", border=True)
        st.metric(
            "ARI (Ward vs K-Means)",
            f"{comp['algorithms']['agglomerative_ward']['ari_vs_kmeans']:.4f}",
            border=True,
        )

    col_pca, col_k = st.columns([1.35, 1.0])

    with col_pca:
        with st.container(border=True):
            st.subheader("Phân bố PCA 2D tương tác (mẫu 3,000 bài hát)")
            sample_n = min(3000, len(df))
            pca_sample = df.sample(n=sample_n, random_state=42)[
                ["track_name", "artists", "track_genre", "popularity", "cluster_label", "pca_1", "pca_2"]
            ]
            pca_chart = (
                alt.Chart(pca_sample)
                .mark_circle(size=28, opacity=0.6)
                .encode(
                    x=alt.X("pca_1:Q", title="PC1 (32.0% Variance)"),
                    y=alt.Y("pca_2:Q", title="PC2 (16.0% Variance)"),
                    color=alt.Color("cluster_label:N", title="Cluster Persona"),
                    tooltip=["track_name:N", "artists:N", "track_genre:N", "popularity:Q", "cluster_label:N"],
                )
                .interactive()
                .properties(height=390)
            )
            st.altair_chart(pca_chart, width="stretch", alt="Interactive PCA 2D scatter plot colored by cluster persona")

    with col_k:
        with st.container(border=True):
            st.subheader("Đánh giá K = 2..10 (Silhouette và Davies-Bouldin)")
            k_df = pd.DataFrame(k_sel["k_evaluations"])
            k_long = k_df.melt(
                id_vars=["k"],
                value_vars=["silhouette", "davies_bouldin"],
                var_name="metric",
                value_name="value",
            )
            k_chart = (
                alt.Chart(k_long)
                .mark_line(point=True)
                .encode(
                    x=alt.X("k:O", title="Number of Clusters (K)"),
                    y=alt.Y("value:Q", title="Metric Value"),
                    color=alt.Color("metric:N", title="Metric"),
                    tooltip=["k:O", "metric:N", "value:Q"],
                )
                .properties(height=200)
            )
            st.altair_chart(k_chart, width="stretch", alt="K-Means silhouette and Davies-Bouldin scores across K=2 to 10")

            st.markdown("**So sánh 3 thuật toán tại K = 6 (mẫu 10,000 bài)**")
            alg_df = pd.DataFrame(comp["algorithms"]).T.reset_index().rename(columns={"index": "algorithm"})
            st.dataframe(
                alg_df,
                hide_index=True,
                width="stretch",
                alt="Comparison of K-Means, Agglomerative Ward, and Gaussian Mixture clustering algorithms",
            )

    with st.container(border=True):
        st.subheader("Hồ sơ chi tiết 6 cụm âm nhạc")
        st.dataframe(
            profiles_df[
                [
                    "cluster",
                    "cluster_label",
                    "track_count",
                    "track_share_pct",
                    "mean_popularity",
                    "hit_rate_pct",
                    "top_genres",
                ]
            ],
            hide_index=True,
            width="stretch",
            alt="Summary profile table for the six K-Means audio clusters",
        )

    radar_path = resolve_path(cfg["outputs"]["figures_dir"]) / "clustering_radar_charts.png"
    if radar_path.is_file():
        with st.container(border=True):
            st.subheader("Biểu đồ Radar và tỷ lệ Hit theo cụm")
            st.image(str(radar_path), width="stretch", alt="Normalized audio feature radar chart and Hit rate by cluster")

else:
    gen_rules_df, hit_rules_df = load_rules_tables()
    if gen_rules_df.empty:
        gen_rules_df = pd.DataFrame(ar_summary["general_rules_summary"]["top_rules"])
    if hit_rules_df.empty:
        hit_rules_df = pd.DataFrame(ar_summary["hit_rules_summary"]["top_rules"])

    with st.container(horizontal=True):
        st.metric(
            "Tổng luật tổng quát",
            f"{ar_summary['general_rules_summary']['rule_count']:,}",
            border=True,
        )
        st.metric(
            "Lift tối đa (tổng quát)",
            f"{ar_summary['general_rules_summary']['max_lift']:.2f}x",
            border=True,
        )
        st.metric(
            "Tổng luật hướng tới Hit",
            f"{ar_summary['hit_rules_summary']['rule_count']:,}",
            border=True,
        )
        st.metric(
            "Lift tối đa (Hit)",
            f"{ar_summary['hit_rules_summary']['max_lift']:.2f}x",
            border=True,
        )

    branch = st.segmented_control(
        "Chọn nhánh luật FP-Growth",
        options=["Luật hướng tới is_hit=Hit", "Luật tổng quát (Âm học và Cụm)"],
        default="Luật hướng tới is_hit=Hit",
        key="ar_branch_select",
    ) or "Luật hướng tới is_hit=Hit"
    active_rules = hit_rules_df if branch == "Luật hướng tới is_hit=Hit" else gen_rules_df

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns(4)
        min_supp_default = 0.015 if branch == "Luật hướng tới is_hit=Hit" else 0.05
        min_conf_default = 0.15 if branch == "Luật hướng tới is_hit=Hit" else 0.40
        min_lift_default = 1.30 if branch == "Luật hướng tới is_hit=Hit" else 1.20

        bkey = "hit" if branch == "Luật hướng tới is_hit=Hit" else "gen"
        min_supp = f1.slider("Min Support", 0.01, 0.30, min_supp_default, 0.005, key=f"ar_supp_{bkey}")
        min_conf = f2.slider("Min Confidence", 0.10, 0.95, min_conf_default, 0.02, key=f"ar_conf_{bkey}")
        min_lift = f3.slider("Min Lift", 1.0, 10.0, min_lift_default, 0.1, key=f"ar_lift_{bkey}")
        kw = f4.text_input("Tìm từ khóa đặc trưng (ví dụ loudness, collab)", value="", key=f"ar_kw_{bkey}")

    filtered_rules = filter_association_rules(
        active_rules,
        min_support=min_supp,
        min_confidence=min_conf,
        min_lift=min_lift,
        keyword=kw,
    )

    st.caption(f"Tìm thấy {len(filtered_rules):,} luật thỏa mãn điều kiện lọc.")

    if filtered_rules.empty:
        st.info("Không có luật nào khớp ngưỡng lọc hiện tại. Hãy giảm ngưỡng Support/Confidence/Lift.")
    else:
        col_scatter, col_top = st.columns(2)
        with col_scatter:
            with st.container(border=True):
                st.subheader("Support vs Confidence (tô màu theo Lift)")
                plot_rules = filtered_rules.head(500)
                sc_chart = (
                    alt.Chart(plot_rules)
                    .mark_circle(size=60, opacity=0.75)
                    .encode(
                        x=alt.X("support:Q", title="Support"),
                        y=alt.Y("confidence:Q", title="Confidence"),
                        color=alt.Color("lift:Q", scale=alt.Scale(scheme="viridis"), title="Lift"),
                        tooltip=["antecedents:N", "consequents:N", "support:Q", "confidence:Q", "lift:Q"],
                    )
                    .interactive()
                    .properties(height=340)
                )
                st.altair_chart(sc_chart, width="stretch", alt="Scatter plot of association rule support versus confidence colored by lift")

        with col_top:
            with st.container(border=True):
                st.subheader("Top 12 luật mạnh nhất theo Lift")
                top12 = filtered_rules.head(12).copy()
                top12["rule_label"] = top12["antecedents"] + " => " + top12["consequents"]
                top_chart = (
                    alt.Chart(top12)
                    .mark_bar(color="#0F766E")
                    .encode(
                        x=alt.X("lift:Q", title="Lift"),
                        y=alt.Y("rule_label:N", sort="-x", title="Rule"),
                        tooltip=["rule_label:N", "support:Q", "confidence:Q", "lift:Q"],
                    )
                    .properties(height=340)
                )
                st.altair_chart(top_chart, width="stretch", alt="Top 12 association rules ranked by Lift")

        with st.container(border=True):
            st.subheader("Danh sách luật chi tiết")
            st.dataframe(
                filtered_rules[["antecedents", "consequents", "support", "confidence", "lift", "rule_length"]].head(200),
                hide_index=True,
                width="stretch",
                alt="Filtered association rules table",
            )
