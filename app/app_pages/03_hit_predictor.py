"""Page 3: Interactive Hit & Cluster Predictor powered by trained joblib pipelines."""

import altair as alt
import pandas as pd
import streamlit as st

from app.dashboard_logic import (
    build_prediction_input_row,
    ensure_artifacts_or_stop,
    find_similar_tracks,
    get_sample_track_presets,
    get_standardized_catalog_matrix,
    load_all_reports,
    load_app_config,
    load_dashboard_dataframe,
    load_trained_models,
    predict_hit_and_cluster,
)

ensure_artifacts_or_stop(require_models=True)

cfg = load_app_config()
df = load_dashboard_dataframe()
reports = load_all_reports()
hit_model, cluster_model = load_trained_models()

clf_report = reports["classification"]
clust_report = reports["clustering"]
cluster_profiles = clust_report["cluster_profiles"]
best_model_label = clf_report["best_model_name"].replace("_", " ").title()
best_threshold = float(clf_report["best_model_threshold"])
is_calibrated = bool(clf_report.get("best_model_calibrated", False))
selected_k = int(clust_report["k_selection"]["selected_k"])

hit_thresh_key = str(int(cfg["classification"]["hit_popularity_threshold"]))
thresh_summary = reports["eda"]["hit_analysis"]["threshold_summary"]
if hit_thresh_key in thresh_summary:
    baseline_hit_pct = float(thresh_summary[hit_thresh_key]["hit_rate_pct"])
else:
    baseline_hit_pct = round(float(df["is_hit"].mean() * 100.0), 2)

cal_badge = "đã hiệu chuẩn xác suất" if is_calibrated else "chưa hiệu chuẩn"
st.caption(
    f"Nhập thông số đặc trưng âm học của một bài hát mới hoặc nạp nhanh từ bài hát mẫu để dự đoán "
    f"xác suất Hit ({best_model_label} - {cal_badge}), phân cụm phong cách (K-Means K={selected_k}) "
    "và tìm 5 bài hát thật gần giống nhất."
)

# Build complete genre list across both primary track_genre and multi-label all_genres
genre_set = set(df["track_genre"].dropna().astype(str).str.strip().str.lower().unique().tolist())
if "all_genres" in df.columns:
    for entry in df["all_genres"].dropna().astype(str):
        genre_set.update(tok.strip().lower() for tok in entry.split(";") if tok.strip())
all_genres = sorted(g for g in genre_set if g)

presets = get_sample_track_presets(df)
preset_names = ["Tùy chỉnh thủ công"] + list(presets.keys())

default_values = {
    "track_genre": "pop" if "pop" in all_genres else all_genres[0],
    "secondary_genres": [],
    "artist_count": 1,
    "explicit": 0,
    "key": 0,
    "mode": 1,
    "time_signature": 4,
    "duration_min": 3.4,
    "danceability": 0.72,
    "energy": 0.75,
    "loudness": -5.5,
    "speechiness": 0.06,
    "acousticness": 0.12,
    "instrumentalness": 0.0,
    "liveness": 0.14,
    "valence": 0.65,
    "tempo": 122.0,
}

with st.container(border=True):
    selected_preset = st.selectbox(
        "Nạp nhanh thông số từ bài hát thật tiêu biểu (tùy chọn)",
        options=preset_names,
        index=0,
        key="pred_preset_select",
    )

active_defaults = (
    presets[selected_preset] if selected_preset in presets else default_values
)

KEY_LABELS = {
    -1: "-1 (Không xác định)",
    0: "0 (C)",
    1: "1 (C# / Db)",
    2: "2 (D)",
    3: "3 (D# / Eb)",
    4: "4 (E)",
    5: "5 (F)",
    6: "6 (F# / Gb)",
    7: "7 (G)",
    8: "8 (G# / Ab)",
    9: "9 (A)",
    10: "10 (A# / Bb)",
    11: "11 (B)",
}
key_options = list(KEY_LABELS.keys())

with st.form("hit_predictor_form", border=True):
    st.subheader("Thông số bài hát đầu vào")
    c1, c2, c3 = st.columns(3)

    with c1:
        genre_idx = (
            all_genres.index(active_defaults["track_genre"])
            if active_defaults["track_genre"] in all_genres
            else 0
        )
        track_genre = st.selectbox("Thể loại chính (track_genre)", options=all_genres, index=genre_idx)
        default_sec = [
            g for g in active_defaults.get("secondary_genres", [])
            if g in all_genres and g != track_genre
        ]
        secondary_genres = st.multiselect(
            "Thể loại phụ (tùy chọn, đa nhãn)",
            options=all_genres,
            default=default_sec,
        )
        artist_count = st.number_input(
            "Số lượng nghệ sĩ tham gia (artist_count)",
            min_value=1,
            max_value=15,
            value=int(active_defaults["artist_count"]),
            step=1,
        )
        explicit = st.selectbox(
            "Nội dung explicit",
            options=[0, 1],
            index=int(active_defaults["explicit"]),
            format_func=lambda v: "Có (Explicit)" if v == 1 else "Không (Clean)",
        )
        duration_min = st.slider(
            "Thời lượng (phút - duration_min)",
            min_value=0.5,
            max_value=12.0,
            value=float(min(max(active_defaults["duration_min"], 0.5), 12.0)),
            step=0.05,
        )
        default_key = int(active_defaults["key"]) if int(active_defaults["key"]) in key_options else 0
        key_val = st.selectbox(
            "Tông nhạc (key)",
            options=key_options,
            index=key_options.index(default_key),
            format_func=lambda v: KEY_LABELS[v],
        )
        mode_val = st.selectbox(
            "Gam nhạc (mode)",
            options=[1, 0],
            index=0 if int(active_defaults["mode"]) == 1 else 1,
            format_func=lambda v: "Major (1 - Trưởng)" if v == 1 else "Minor (0 - Thứ)",
        )

    with c2:
        danceability = st.slider("Danceability", 0.0, 1.0, float(active_defaults["danceability"]), 0.01)
        energy = st.slider("Energy", 0.0, 1.0, float(active_defaults["energy"]), 0.01)
        loudness = st.slider("Loudness (dB)", -25.0, 3.0, float(min(max(active_defaults["loudness"], -25.0), 3.0)), 0.1)
        valence = st.slider("Valence (độ tích cực)", 0.0, 1.0, float(active_defaults["valence"]), 0.01)
        tempo = st.slider("Tempo (BPM, 0 = không đo được)", 0.0, 220.0, float(min(max(active_defaults["tempo"], 0.0), 220.0)), 0.5)

    with c3:
        acousticness = st.slider("Acousticness", 0.0, 1.0, float(active_defaults["acousticness"]), 0.01)
        instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, float(active_defaults["instrumentalness"]), 0.01)
        speechiness = st.slider("Speechiness", 0.0, 1.0, float(active_defaults["speechiness"]), 0.01)
        liveness = st.slider("Liveness", 0.0, 1.0, float(active_defaults["liveness"]), 0.01)
        ts_options = [0, 1, 3, 4, 5]
        ts_default = int(active_defaults["time_signature"]) if int(active_defaults["time_signature"]) in ts_options else 4
        time_signature = st.selectbox("Nhịp (time_signature)", options=ts_options, index=ts_options.index(ts_default))

    st.form_submit_button("Dự đoán tiềm năng Hit và phân cụm", type="primary", width="stretch")

raw_inputs = {
    "track_genre": track_genre,
    "secondary_genres": secondary_genres,
    "artist_count": artist_count,
    "explicit": explicit,
    "key": key_val,
    "mode": mode_val,
    "time_signature": time_signature,
    "duration_min": duration_min,
    "danceability": danceability,
    "energy": energy,
    "loudness": loudness,
    "speechiness": speechiness,
    "acousticness": acousticness,
    "instrumentalness": instrumentalness,
    "liveness": liveness,
    "valence": valence,
    "tempo": tempo,
}

input_df = build_prediction_input_row(raw_inputs, cfg)
pred = predict_hit_and_cluster(
    input_df=input_df,
    hit_model=hit_model,
    cluster_model=cluster_model,
    config=cfg,
    threshold=best_threshold,
    cluster_profiles=cluster_profiles,
)

# Results KPI Row
with st.container(horizontal=True):
    if is_calibrated:
        delta_vs_baseline = round(pred["hit_probability_pct"] - baseline_hit_pct, 2)
        st.metric(
            "Xác suất thành Hit (đã hiệu chuẩn)",
            f"{pred['hit_probability_pct']:.2f}%",
            f"{delta_vs_baseline:+.2f}% so với nền {baseline_hit_pct:.2f}%",
            border=True,
        )
    else:
        delta_vs_thresh = round(pred["hit_probability_pct"] - best_threshold * 100.0, 2)
        st.metric(
            "Điểm tiềm năng Hit",
            f"{pred['hit_probability_pct']:.2f}%",
            f"{delta_vs_thresh:+.2f}% so với ngưỡng {best_threshold*100:.1f}%",
            border=True,
        )
    st.metric(
        f"Kết quả phân loại (ngưỡng {best_threshold:.2f})",
        pred["predicted_label"],
        border=True,
    )
    st.metric(
        f"Cụm âm nhạc (K-Means K={selected_k})",
        f"C{pred['cluster_id']}: {pred['cluster_label']}",
        border=True,
    )
    st.metric(
        "Tỷ lệ Hit trung bình của cụm",
        f"{pred['cluster_hit_rate_pct']:.2f}%",
        border=True,
    )

# Feature Comparison vs Assigned Cluster + 5 Nearest Real Tracks
col_cmp, col_sim = st.columns([1.0, 1.35])

with col_cmp:
    with st.container(border=True):
        st.subheader("Đối chiếu đặc trưng [0, 1] với trung bình cụm")
        unit_features = [
            "danceability",
            "energy",
            "valence",
            "acousticness",
            "instrumentalness",
            "speechiness",
            "liveness",
        ]
        prof = pred["cluster_profile"]
        cmp_rows = []
        for feat in unit_features:
            cmp_rows.append({"feature": feat, "source": "Bài hát nhập", "value": float(raw_inputs[feat])})
            cmp_rows.append({"feature": feat, "source": f"Trung bình C{pred['cluster_id']}", "value": float(prof.get(feat, 0.0))})
        cmp_df = pd.DataFrame(cmp_rows)
        cmp_chart = (
            alt.Chart(cmp_df)
            .mark_bar()
            .encode(
                x=alt.X("feature:N", title="Audio feature"),
                y=alt.Y("value:Q", title="Value (0 - 1)", scale=alt.Scale(domain=[0, 1])),
                xOffset="source:N",
                color=alt.Color(
                    "source:N",
                    scale=alt.Scale(range=["#1DB954", "#64748B"]),
                    title="Series",
                ),
                tooltip=["feature:N", "source:N", "value:Q"],
            )
            .properties(height=320)
        )
        st.altair_chart(cmp_chart, width="stretch", alt="Audio feature comparison between input track and assigned cluster mean")

with col_sim:
    with st.container(border=True):
        st.subheader("Top 5 bài hát thật gần giống nhất trong kho dữ liệu")
        cluster_cols = tuple(cfg["clustering"]["features"])
        first_id = str(df["track_id"].iloc[0]) if "track_id" in df.columns and len(df) > 0 else ""
        catalog_mat = get_standardized_catalog_matrix(
            df,
            cluster_model,
            cluster_cols,
            cache_key=f"{len(df)}_{first_id}_{selected_k}",
        )
        similar_df = find_similar_tracks(
            input_df=input_df,
            dashboard_df=df,
            cluster_model=cluster_model,
            feature_cols=list(cluster_cols),
            top_k=5,
            catalog_mat=catalog_mat,
        )
        st.dataframe(
            similar_df[
                [
                    "track_name",
                    "artists",
                    "track_genre",
                    "popularity",
                    "cluster_label",
                    "similarity_pct",
                ]
            ],
            hide_index=True,
            width="stretch",
            alt="Top 5 nearest real Spotify tracks in standardized audio feature space",
        )
        if pred["cluster_top_genres"]:
            st.caption(f"Thể loại tiêu biểu của cụm C{pred['cluster_id']}: {pred['cluster_top_genres']}")
