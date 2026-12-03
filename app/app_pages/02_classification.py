"""Page 2: Classification model comparison, calibration, ablation, threshold tuning, and importance."""

import altair as alt
import pandas as pd
import streamlit as st

from app.dashboard_logic import (
    compute_threshold_metrics,
    ensure_artifacts_or_stop,
    load_all_reports,
    load_app_config,
    load_dashboard_dataframe,
)
from src.config import resolve_path

ensure_artifacts_or_stop(require_models=False)

cfg = load_app_config()
df = load_dashboard_dataframe()
reports = load_all_reports()
clf_report = reports["classification"]

ds_info = clf_report["dataset"]
train_rows = int(ds_info["train_rows"])
test_rows = int(ds_info["test_rows"])
best_name = clf_report["best_model_name"]
best_threshold = float(clf_report["best_model_threshold"])
cal_info = clf_report.get("calibration", {})
is_calibrated = bool(cal_info.get("enabled", False))

best_test = (
    cal_info["test_metrics_at_oof_threshold"]
    if is_calibrated and "test_metrics_at_oof_threshold" in cal_info
    else clf_report["models"][best_name]["test_metrics_at_oof_threshold"]
)
best_cv = clf_report["models"][best_name]["cv_metrics"]
cv_folds = int(clf_report["models"][best_name].get("cv_folds", cfg["classification"]["cv_folds"]))

cal_note = (
    f"kèm hiệu chuẩn xác suất ({cal_info.get('method', 'isotonic')})"
    if is_calibrated
    else "chưa bật hiệu chuẩn xác suất"
)
st.caption(
    f"So sánh {len(clf_report['models'])} mô hình phân loại bọc trong Pipeline chống rò rỉ dữ liệu "
    f"({train_rows:,} bài Train qua Stratified {cv_folds}-Fold CV và {test_rows:,} bài Hold-out Test, {cal_note})."
)

# KPI Row
with st.container(horizontal=True):
    st.metric("Mô hình tốt nhất", best_name.replace("_", " ").title(), border=True)
    st.metric("CV PR-AUC", f"{best_cv['pr_auc']['mean']:.4f}", border=True)
    st.metric("Test PR-AUC", f"{best_test['pr_auc']:.4f}", border=True)
    st.metric("Test ROC-AUC", f"{best_test['roc_auc']:.4f}", border=True)
    if "brier_score" in best_test:
        st.metric("Test Brier Score", f"{best_test['brier_score']:.4f}", border=True)
    st.metric("Ngưỡng tối ưu OOF", f"{best_threshold:.2f}", border=True)

# Model Comparison Table + Chart
comp_rows = []
for name, res in clf_report["models"].items():
    row = {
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
    if "brier_score" in res["test_metrics_at_oof_threshold"]:
        row["test_brier_raw"] = res["test_metrics_at_oof_threshold"]["brier_score"]
    comp_rows.append(row)
comp_df = pd.DataFrame(comp_rows).sort_values("cv_pr_auc", ascending=False)

with st.container(border=True):
    st.subheader(f"Bảng so sánh {len(comp_df)} mô hình ({cv_folds}-Fold CV và Hold-out Test)")
    st.dataframe(
        comp_df,
        hide_index=True,
        width="stretch",
        alt="Comparison table of classification models across CV and test sets",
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
        test_label = f"Hold-out Test ({test_rows:,})"
        train_label = f"OOF Train ({train_rows:,})"
        split_choice = st.segmented_control(
            "Tập dữ liệu đánh giá",
            options=[test_label, train_label],
            default=test_label,
            key="clf_split_choice",
        ) or test_label
        split_key = "test" if split_choice == test_label else "train"
        live_threshold = st.slider(
            "Ngưỡng xác suất dự đoán Hit",
            min_value=0.05,
            max_value=0.95,
            value=min(max(best_threshold, 0.05), 0.95),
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

# Deep-dive diagnostics: Calibration, Ablation (Audio-Only), Artist-Grouped CV
ablation = clf_report.get("ablation_audio_only")
grouped_cv = clf_report.get("artist_grouped_cv")
cal_diag = cal_info.get("diagnostics") if is_calibrated else None

if cal_diag or ablation or grouped_cv:
    with st.container(border=True):
        st.subheader("Kiểm định bổ sung: Hiệu chuẩn xác suất, Ablation và Chống trùng nghệ sĩ")
        diag_cols = st.columns(3)

        with diag_cols[0]:
            st.markdown("**1. Hiệu chuẩn xác suất (Calibration)**")
            if cal_diag:
                st.write(
                    f"- Brier Score: `{cal_diag['raw_brier_score']:.4f}` -> **`{cal_diag['calibrated_brier_score']:.4f}`**\n"
                    f"- ECE: `{cal_diag['raw_ece']:.4f}` -> **`{cal_diag['calibrated_ece']:.4f}`**\n"
                    f"- Xác suất TB: `{cal_diag['raw_mean_predicted_prob']*100:.2f}%` -> "
                    f"**`{cal_diag['calibrated_mean_predicted_prob']*100:.2f}%`** "
                    f"(thực tế `{cal_diag['actual_positive_rate']*100:.2f}%`)"
                )
            else:
                st.info("Chưa bật hiệu chuẩn xác suất.")

        with diag_cols[1]:
            st.markdown("**2. Ablation: Chỉ dùng Audio Features**")
            if ablation:
                a_test = ablation["test_metrics_at_oof_threshold"]
                st.write(
                    f"- Số đặc trưng (bỏ thể loại): `{ablation['audio_only_feature_count']}`\n"
                    f"- Test PR-AUC: **`{a_test['pr_auc']:.4f}`** (giảm `{ablation['test_pr_auc_drop_without_genre']:.4f}`)\n"
                    f"- Test ROC-AUC: **`{a_test['roc_auc']:.4f}`** (giảm `{ablation['test_roc_auc_drop_without_genre']:.4f}`)\n"
                    f"- Test F1: `{a_test['f1']:.4f}`"
                )
            else:
                st.info("Chưa chạy thực nghiệm Ablation.")

        with diag_cols[2]:
            st.markdown("**3. Artist-Grouped CV (Nghệ sĩ chưa từng thấy)**")
            if grouped_cv:
                g_cv = grouped_cv["cv_metrics"]
                st.write(
                    f"- Nhóm nghệ sĩ chính: `{grouped_cv['unique_primary_artists']:,}`\n"
                    f"- Grouped CV PR-AUC: **`{g_cv['pr_auc']['mean']:.4f}`** "
                    f"(`{grouped_cv['cv_pr_auc_delta_vs_stratified']:+.4f}` so với Stratified CV)\n"
                    f"- Grouped CV ROC-AUC: **`{g_cv['roc_auc']['mean']:.4f}`**\n"
                    f"- Grouped OOF F1: `{grouped_cv['oof_f1_at_best_threshold']:.4f}`"
                )
            else:
                st.info("Chưa chạy Artist-Grouped CV.")

# Permutation Feature Importance + ROC/PR & Calibration static curves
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
        st.subheader("Đường cong ROC, Precision-Recall và Hiệu chuẩn")
        figures_dir = resolve_path(cfg["outputs"]["figures_dir"])
        roc_path = figures_dir / "classification_roc_pr_curves.png"
        if roc_path.is_file():
            st.image(
                str(roc_path),
                width="stretch",
                alt="ROC and Precision-Recall curves across classification models",
            )
        else:
            st.info("Chưa có tệp biểu đồ ROC/PR trong outputs/figures/.")

        cal_path = figures_dir / "classification_calibration_curve.png"
        if cal_path.is_file():
            st.image(
                str(cal_path),
                width="stretch",
                alt="Reliability curve comparing uncalibrated versus calibrated Hit probabilities",
            )
