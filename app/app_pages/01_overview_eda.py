"""Page 1: Overview KPIs and interactive Exploratory Data Analysis (EDA)."""

import altair as alt
import pandas as pd
import streamlit as st

from app.dashboard_logic import load_all_reports, load_app_config, load_dashboard_dataframe
from src.config import resolve_path

cfg = load_app_config()
df = load_dashboard_dataframe()
reports = load_all_reports()
eda_summary = reports["eda"]
hit_threshold = int(cfg["classification"]["hit_popularity_threshold"])

st.caption(
    f"Khám phá {len(df):,} bài hát Spotify đã làm sạch qua 113 thể loại "
    f"(ngưỡng Hit: popularity >= {hit_threshold})."
)

# Sidebar filters
with st.sidebar:
    st.header("Bộ lọc dữ liệu EDA")
    all_genres = sorted(df["track_genre"].unique().tolist())
    selected_genres = st.multiselect(
        "Lọc theo thể loại (để trống để lấy tất cả)",
        options=all_genres,
        default=[],
        key="eda_genres",
    )
    all_clusters = sorted(df["cluster_label"].unique().tolist())
    selected_clusters = st.multiselect(
        "Lọc theo cụm âm nhạc",
        options=all_clusters,
        default=[],
        key="eda_clusters",
    )
    explicit_choice = st.segmented_control(
        "Nhãn explicit",
        options=["Tất cả", "Non-explicit", "Explicit"],
        default="Tất cả",
        key="eda_explicit",
    )
    pop_range = st.slider(
        "Khoảng popularity",
        min_value=0,
        max_value=100,
        value=(0, 100),
        key="eda_pop_range",
    )

filtered = df.loc[(df["popularity"] >= pop_range[0]) & (df["popularity"] <= pop_range[1])]
if selected_genres:
    filtered = filtered.loc[filtered["track_genre"].isin(selected_genres)]
if selected_clusters:
    filtered = filtered.loc[filtered["cluster_label"].isin(selected_clusters)]
if explicit_choice == "Non-explicit":
    filtered = filtered.loc[filtered["explicit"] == 0]
elif explicit_choice == "Explicit":
    filtered = filtered.loc[filtered["explicit"] == 1]

# KPI Row
n_tracks = len(filtered)
n_genres = int(filtered["track_genre"].nunique()) if n_tracks else 0
hit_rate = float(filtered["is_hit"].mean() * 100.0) if n_tracks else 0.0
zero_pop_rate = float((filtered["popularity"] == 0).mean() * 100.0) if n_tracks else 0.0
mean_pop = float(filtered["popularity"].mean()) if n_tracks else 0.0

with st.container(horizontal=True):
    st.metric("Tổng số bài hát", f"{n_tracks:,}", border=True)
    st.metric("Số thể loại", f"{n_genres:,}", border=True)
    st.metric(f"Tỷ lệ Hit (>= {hit_threshold})", f"{hit_rate:.2f}%", border=True)
    st.metric("Popularity trung bình", f"{mean_pop:.1f}", border=True)
    st.metric("Tỷ lệ popularity = 0", f"{zero_pop_rate:.2f}%", border=True)

if filtered.empty:
    st.warning("Không có bài hát nào khớp bộ lọc hiện tại.", title="Dữ liệu trống")
    st.stop()

# Interactive Charts Row
col_left, col_right = st.columns(2)

with col_left:
    with st.container(border=True):
        st.subheader("Phân bố popularity theo bộ lọc")
        pop_hist_df = (
            pd.cut(filtered["popularity"], bins=range(0, 105, 5), right=False, include_lowest=True)
            .value_counts()
            .sort_index()
            .reset_index()
        )
        pop_hist_df.columns = ["popularity_bin", "track_count"]
        pop_hist_df["bin_start"] = [interval.left for interval in pop_hist_df["popularity_bin"]]
        pop_hist_df["group"] = pop_hist_df["bin_start"].apply(
            lambda x: "Hit" if x >= hit_threshold else "Not Hit"
        )
        pop_chart = (
            alt.Chart(pop_hist_df)
            .mark_bar()
            .encode(
                x=alt.X("bin_start:O", title="Popularity bin (step 5)"),
                y=alt.Y("track_count:Q", title="Track count"),
                color=alt.Color(
                    "group:N",
                    scale=alt.Scale(domain=["Not Hit", "Hit"], range=["#94A3B8", "#1DB954"]),
                    title="Group",
                ),
                tooltip=["bin_start:O", "track_count:Q", "group:N"],
            )
            .properties(height=320)
        )
        st.altair_chart(pop_chart, width="stretch", alt="Track popularity histogram by Hit status")

with col_right:
    with st.container(border=True):
        st.subheader("Top 15 thể loại có tỷ lệ Hit cao nhất")
        genre_agg = (
            filtered.groupby("track_genre", as_index=False)
            .agg(track_count=("popularity", "count"), hit_rate=("is_hit", "mean"))
        )
        min_req = 100 if len(filtered) > 5000 else 1
        eligible = genre_agg.loc[genre_agg["track_count"] >= min_req].copy()
        if eligible.empty:
            eligible = genre_agg.copy()
        eligible["hit_rate_pct"] = (eligible["hit_rate"] * 100.0).round(2)
        top_genres_df = eligible.sort_values(
            by=["hit_rate_pct", "track_count"], ascending=[False, False]
        ).head(15)

        genre_chart = (
            alt.Chart(top_genres_df)
            .mark_bar(color="#1DB954")
            .encode(
                x=alt.X("hit_rate_pct:Q", title="Hit rate (%)"),
                y=alt.Y("track_genre:N", sort="-x", title="Track genre"),
                tooltip=["track_genre:N", "track_count:Q", "hit_rate_pct:Q"],
            )
            .properties(height=320)
        )
        st.altair_chart(genre_chart, width="stretch", alt="Top 15 genres ranked by Hit rate")

# Mann-Whitney U table & Zero-popularity correlation comparison
col_mw, col_zero = st.columns(2)

with col_mw:
    with st.container(border=True):
        st.subheader("Kiểm định Mann-Whitney U (Hit vs Not Hit)")
        mw_df = pd.DataFrame(eda_summary["hit_analysis"]["mann_whitney_tests"]).T.reset_index()
        mw_df = mw_df.rename(columns={"index": "feature"})
        mw_df["abs_effect"] = mw_df["rank_biserial_corr"].abs()
        mw_df = mw_df.sort_values("abs_effect", ascending=False).drop(columns=["abs_effect"])
        st.dataframe(
            mw_df[["feature", "hit_mean", "not_hit_mean", "rank_biserial_corr", "p_value"]],
            hide_index=True,
            width="stretch",
            alt="Mann-Whitney U statistical test results comparing Hit and Not Hit tracks",
        )

with col_zero:
    with st.container(border=True):
        st.subheader("Ảnh hưởng nhóm popularity = 0 tới tương quan")
        corr_df = pd.DataFrame(
            eda_summary["zero_popularity_analysis"]["correlation_comparison_with_popularity"]
        ).T.reset_index()
        corr_df = corr_df.rename(columns={"index": "feature"})
        corr_df["abs_nz"] = corr_df["nonzero_spearman"].abs()
        corr_df = corr_df.sort_values("abs_nz", ascending=False).drop(columns=["abs_nz"])
        st.dataframe(
            corr_df,
            hide_index=True,
            width="stretch",
            alt="Correlation with popularity comparing all tracks versus non-zero popularity tracks",
        )

# Optional static EDA gallery guarded by toggle
show_static_eda = st.toggle(
    "Hiển thị bộ biểu đồ EDA tĩnh đã xuất (PNG)",
    value=False,
    key="eda_show_png",
)
if show_static_eda:
    figures_dir = resolve_path(cfg["outputs"]["figures_dir"])
    for fig_name in eda_summary.get("generated_figures", []):
        fig_path = figures_dir / fig_name
        if fig_path.is_file():
            with st.container(border=True):
                st.caption(fig_name)
                st.image(str(fig_path), width="stretch", alt=f"Static EDA figure {fig_name}")
