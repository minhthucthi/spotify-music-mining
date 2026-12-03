"""Page 4: Clustering exploration (PCA 2D & profiles) and FP-Growth Association Rules."""

import math

import altair as alt
import pandas as pd
import streamlit as st

from app.dashboard_logic import (
    ensure_artifacts_or_stop,
    filter_association_rules,
    load_all_reports,
    load_app_config,
    load_dashboard_dataframe,
    load_pipeline_summary,
    load_rules_tables,
)
from src.config import resolve_path

ensure_artifacts_or_stop(require_models=False)

cfg = load_app_config()
df = load_dashboard_dataframe()
reports = load_all_reports()
pipeline_summary = load_pipeline_summary()
clust_report = reports["clustering"]
ar_summary = reports["association_rules"]

selected_k = int(clust_report["k_selection"]["selected_k"])
n_clust_features = int(clust_report["dataset"]["feature_count"])

st.caption(
    f"Khám phá cấu trúc {selected_k} cụm âm nhạc K-Means ({n_clust_features} đặc trưng âm học liên tục) "
    "và bộ lọc tương tác cho các luật kết hợp FP-Growth (nhánh tổng quát và nhánh hướng tới is_hit=Hit)."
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
    comp_sample_n = int(comp["sample_size"])

    pca_var = (
        pipeline_summary.get("stages", {})
        .get("dashboard_data", {})
        .get("details", {})
        .get("pca_explained_variance_pct", {})
    )
    pc1_label = f"PC1 ({pca_var['pca_1']:.1f}% Variance)" if "pca_1" in pca_var else "PC1"
    pc2_label = f"PC2 ({pca_var['pca_2']:.1f}% Variance)" if "pca_2" in pca_var else "PC2"

    with st.container(horizontal=True):
        st.metric("Số cụm K được chọn", str(selected_k), border=True)
        st.metric(f"Silhouette (K={selected_k})", f"{k_sel['selected_k_metrics']['silhouette']:.4f}", border=True)
        st.metric(f"Davies-Bouldin (K={selected_k})", f"{k_sel['selected_k_metrics']['davies_bouldin']:.4f}", border=True)
        st.metric(
            "ARI (Ward vs K-Means)",
            f"{comp['algorithms']['agglomerative_ward']['ari_vs_kmeans']:.4f}",
            border=True,
        )

    col_pca, col_k = st.columns([1.3, 1.0])

    with col_pca:
        with st.container(border=True):
            sample_n = min(3000, len(df))
            st.subheader(f"Phân bố PCA 2D tương tác (mẫu {sample_n:,} bài hát)")
            pca_sample = df.sample(n=sample_n, random_state=42)[
                ["track_name", "artists", "track_genre", "popularity", "cluster_label", "pca_1", "pca_2"]
            ]
            pca_chart = (
                alt.Chart(pca_sample)
                .mark_circle(size=28, opacity=0.6)
                .encode(
                    x=alt.X("pca_1:Q", title=pc1_label),
                    y=alt.Y("pca_2:Q", title=pc2_label),
                    color=alt.Color("cluster_label:N", title="Cluster Persona"),
                    tooltip=["track_name:N", "artists:N", "track_genre:N", "popularity:Q", "cluster_label:N"],
                )
                .interactive()
                .properties(height=420)
            )
            st.altair_chart(pca_chart, width="stretch", alt="Interactive PCA 2D scatter plot colored by cluster persona")

    with col_k:
        with st.container(border=True):
            st.subheader(f"Đánh giá K = {k_sel['k_min']}..{k_sel['k_max']} (trục Y độc lập)")
            k_df = pd.DataFrame(k_sel["k_evaluations"])
            selected_rule = alt.Chart(pd.DataFrame({"k": [selected_k]})).mark_rule(
                color="#D97706", strokeDash=[4, 4], strokeWidth=1.8
            ).encode(x="k:O")

            sil_chart = (
                alt.Chart(k_df)
                .mark_line(point=True, color="#0F766E")
                .encode(
                    x=alt.X("k:O", title=""),
                    y=alt.Y("silhouette:Q", title="Silhouette (Higher)"),
                    tooltip=["k:O", "silhouette:Q", "calinski_harabasz:Q"],
                )
                .properties(height=120)
            ) + selected_rule

            db_chart = (
                alt.Chart(k_df)
                .mark_line(point=True, color="#DC2626")
                .encode(
                    x=alt.X("k:O", title="Number of Clusters (K)"),
                    y=alt.Y("davies_bouldin:Q", title="Davies-Bouldin (Lower)"),
                    tooltip=["k:O", "davies_bouldin:Q", "inertia:Q"],
                )
                .properties(height=120)
            ) + selected_rule

            k_combined = alt.vconcat(sil_chart, db_chart).resolve_scale(y="independent")
            st.altair_chart(
                k_combined,
                width="stretch",
                alt="Independent Silhouette and Davies-Bouldin curves across K values",
            )
            if k_sel.get("selection_rationale"):
                st.caption(k_sel["selection_rationale"])

            st.markdown(f"**So sánh 3 thuật toán tại K = {selected_k} (mẫu {comp_sample_n:,} bài)**")
            alg_df = pd.DataFrame(comp["algorithms"]).T.reset_index().rename(columns={"index": "algorithm"})
            st.dataframe(
                alg_df,
                hide_index=True,
                width="stretch",
                alt="Comparison of K-Means, Agglomerative Ward, and Gaussian Mixture clustering algorithms",
            )

    with st.container(border=True):
        st.subheader(f"Hồ sơ chi tiết {selected_k} cụm âm nhạc")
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
            alt="Summary profile table for the K-Means audio clusters",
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

    gen_max_lift = ar_summary["general_rules_summary"].get("max_lift") or 0.0
    hit_max_lift = ar_summary["hit_rules_summary"].get("max_lift") or 0.0

    with st.container(horizontal=True):
        st.metric(
            "Tổng luật tổng quát",
            f"{ar_summary['general_rules_summary']['rule_count']:,}",
            border=True,
        )
        st.metric(
            "Lift tối đa (tổng quát)",
            f"{gen_max_lift:.2f}x",
            border=True,
        )
        st.metric(
            "Tổng luật hướng tới Hit",
            f"{ar_summary['hit_rules_summary']['rule_count']:,}",
            border=True,
        )
        st.metric(
            "Lift tối đa (Hit)",
            f"{hit_max_lift:.2f}x",
            border=True,
        )

    branch = st.segmented_control(
        "Chọn nhánh luật FP-Growth",
        options=["Luật hướng tới is_hit=Hit", "Luật tổng quát (Âm học và Cụm)"],
        default="Luật hướng tới is_hit=Hit",
        key="ar_branch_select",
    ) or "Luật hướng tới is_hit=Hit"
    is_hit_branch = branch == "Luật hướng tới is_hit=Hit"
    active_rules = hit_rules_df if is_hit_branch else gen_rules_df

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns(4)
        ar_cfg = cfg["association_rules"]
        min_supp_default = float(
            ar_cfg["hit_rules"]["min_support"] if is_hit_branch else ar_cfg["min_support"]
        )
        min_conf_default = float(
            ar_cfg["hit_rules"]["min_confidence"] if is_hit_branch else ar_cfg["min_confidence"]
        )
        min_lift_default = float(
            ar_cfg["hit_rules"]["min_lift"] if is_hit_branch else ar_cfg["min_lift"]
        )

        observed_max_lift = (
            float(active_rules["lift"].max())
            if (not active_rules.empty and "lift" in active_rules.columns)
            else 2.0
        )
        lift_slider_max = max(
            round(min_lift_default + 0.5, 2),
            round(math.ceil(observed_max_lift * 10.0) / 10.0, 2),
        )
        lift_step = 0.05 if is_hit_branch else 0.1

        bkey = "hit" if is_hit_branch else "gen"
        min_supp = f1.slider("Min Support", 0.01, 0.30, min(min_supp_default, 0.30), 0.005, key=f"ar_supp_{bkey}")
        min_conf = f2.slider("Min Confidence", 0.10, 0.95, min(min_conf_default, 0.95), 0.02, key=f"ar_conf_{bkey}")
        min_lift = f3.slider(
            "Min Lift",
            1.0,
            lift_slider_max,
            min(min_lift_default, lift_slider_max),
            lift_step,
            key=f"ar_lift_{bkey}",
        )
        kw = f4.text_input("Tìm từ khóa đặc trưng (ví dụ loudness, macro_genre, collab)", value="", key=f"ar_kw_{bkey}")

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
                    .properties(height=360)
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
                        y=alt.Y(
                            "rule_label:N",
                            sort="-x",
                            title="Rule",
                            axis=alt.Axis(labelLimit=380),
                        ),
                        tooltip=["rule_label:N", "support:Q", "confidence:Q", "lift:Q"],
                    )
                    .properties(height=360)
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
