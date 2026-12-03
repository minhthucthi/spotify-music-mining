"""Page 2: Classification model comparison, live threshold tuning, and feature importance."""

import altair as alt
import pandas as pd
import streamlit as st

from app.dashboard_logic import (
    compute_threshold_metrics,
    load_all_reports,
    load_app_config,
    load_dashboard_dataframe,
)
from src.config import resolve_path

cfg = load_app_config()
df = load_dashboard_dataframe()
reports = load_all_reports()
clf_report = reports["classification"]

best_name = clf_report["best_model_name"]
best_threshold = float(clf_report["best_model_threshold"])
best_test = clf_report["models"][best_name]["test_metrics_at_oof_threshold"]
best_cv = clf_report["models"][best_name]["cv_metrics"]

st.caption(
    "So sánh 4 mô hình phân loại bọc trong Pipeline chống rò rỉ dữ liệu "
    "(71,780 bài Train qua Stratified 5-Fold CV và 17,945 bài Hold-out Test)."
)

# KPI Row
with st.container(horizontal=True):
    st.metric("Mô hình tốt nhất", best_name.replace("_", " ").title(), border=True)
    st.metric("CV PR-AUC", f"{best_cv['pr_auc']['mean']:.4f}", border=True)
    st.metric("Test PR-AUC", f"{best_test['pr_auc']:.4f}", border=True)
    st.metric("Test ROC-AUC", f"{best_test['roc_auc']:.4f}", border=True)
    st.metric("Ngưỡng tối ưu OOF", f"{best_threshold:.2f}", border=True)

# Model Comparison Table + Chart
comp_rows = []
for name, res in clf_report["models"].items():
    comp_rows.append(
        {
            "model": name,
            "cv_pr_auc": res["cv_metrics"]["pr_auc"]["mean"],
            "cv_roc_auc": res["cv_metrics"]["roc_auc"]["mean"],
            "test_pr_auc": res["test_metrics_at_oof_threshold"]["pr_auc"],
            "test_roc_auc": res["test_metrics_at_oof_threshold"]["roc_auc"],
            "oof_threshold": res["oof_tuned_threshold"],
            "test_f1_default": res["test_metrics_at_0_5"]["f1"],
            "test_f1_tuned": res["test_metrics_at_oof_threshold"]["f1"],
            "test_precision_tuned": res["test_metrics_at_oof_threshold"]["precision"],
            "test_recall_tuned": res["test_metrics_at_oof_threshold"]["recall"],
        }
    )
comp_df = pd.DataFrame(comp_rows).sort_values("cv_pr_auc", ascending=False)

with st.container(border=True):
    st.subheader("Bảng so sánh 4 mô hình (5-Fold CV và Hold-out Test)")
    st.dataframe(
        comp_df,
        hide_index=True,
        width="stretch",
        alt="Comparison table of four classification models across CV and test sets",
    )

col_chart, col_thresh = st.columns([1.1, 1.0])

with col_chart:
    with st.container(border=True):
        st.subheader("Đối chiếu PR-AUC, ROC-AUC và F1 trên tập Test")
        melted = comp_df.melt(
            id_vars=["model"],
            value_vars=["test_pr_auc", "test_roc_auc", "test_f1_tuned"],
            var_name="metric",
            value_name="score",
        )
        metric_labels = {
            "test_pr_auc": "Test PR-AUC",
            "test_roc_auc": "Test ROC-AUC",
            "test_f1_tuned": "Test F1 (OOF Tuned)",
        }
        melted["metric"] = melted["metric"].map(metric_labels)
        bar_chart = (
            alt.Chart(melted)
            .mark_bar()
            .encode(
                x=alt.X("model:N", title="Model"),
                y=alt.Y("score:Q", title="Score", scale=alt.Scale(domain=[0, 1])),
                xOffset="metric:N",
                color=alt.Color(
                    "metric:N",
                    scale=alt.Scale(range=["#1DB954", "#1D4ED8", "#D97706"]),
                    title="Metric",
                ),
                tooltip=["model:N", "metric:N", "score:Q"],
            )
            .properties(height=320)
        )
        st.altair_chart(bar_chart, width="stretch", alt="Grouped bar chart comparing test metrics by model")

with col_thresh:
    with st.container(border=True):
        st.subheader("Tinh chỉnh ngưỡng quyết định trực tiếp")
        split_choice = st.segmented_control(
            "Tập dữ liệu đánh giá",
            options=["Hold-out Test (17,945)", "OOF Train (71,780)"],
            default="Hold-out Test (17,945)",
            key="clf_split_choice",
        ) or "Hold-out Test (17,945)"
        split_key = "test" if split_choice == "Hold-out Test (17,945)" else "train"
        live_threshold = st.slider(
            "Ngưỡng xác suất dự đoán Hit",
            min_value=0.05,
            max_value=0.95,
            value=best_threshold,
            step=0.01,
            key="clf_live_threshold",
        )
        live_metrics = compute_threshold_metrics(df, threshold=live_threshold, split_filter=split_key)
        cm = live_metrics["confusion_matrix"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{live_metrics['accuracy']:.4f}")
        m2.metric("Precision", f"{live_metrics['precision']:.4f}")
        m3.metric("Recall", f"{live_metrics['recall']:.4f}")
        m4.metric("F1 (Hit)", f"{live_metrics['f1']:.4f}")

        cm_df = pd.DataFrame(
            [
                {"Thực tế": "Not Hit (0)", "Dự đoán Not Hit": cm["tn"], "Dự đoán Hit": cm["fp"]},
                {"Thực tế": "Hit (1)", "Dự đoán Not Hit": cm["fn"], "Dự đoán Hit": cm["tp"]},
            ]
        )
        st.dataframe(
            cm_df,
            hide_index=True,
            width="stretch",
            alt="Live confusion matrix at selected probability threshold",
        )

# Permutation Feature Importance + ROC/PR static curve
col_imp, col_roc = st.columns(2)

with col_imp:
    with st.container(border=True):
        st.subheader("Top 15 đặc trưng quan trọng (Permutation Importance)")
        perm_df = pd.DataFrame(
            clf_report["feature_importance"]["grouped_permutation_importance"]
        ).head(15)
        imp_chart = (
            alt.Chart(perm_df)
            .mark_bar(color="#1D4ED8")
            .encode(
                x=alt.X("importance_mean:Q", title="Mean PR-AUC Drop"),
                y=alt.Y("feature:N", sort="-x", title="Raw Feature"),
                tooltip=["feature:N", "importance_mean:Q", "importance_std:Q"],
            )
            .properties(height=380)
        )
        st.altair_chart(imp_chart, width="stretch", alt="Top 15 features by permutation importance")

with col_roc:
    with st.container(border=True):
        st.subheader("Đường cong ROC và Precision-Recall (Hold-out Test)")
        roc_path = resolve_path(cfg["outputs"]["figures_dir"]) / "classification_roc_pr_curves.png"
        if roc_path.is_file():
            st.image(
                str(roc_path),
                width="stretch",
                alt="ROC and Precision-Recall curves across four classification models",
            )
        else:
            st.info("Chưa có tệp biểu đồ ROC/PR trong outputs/figures/.")
