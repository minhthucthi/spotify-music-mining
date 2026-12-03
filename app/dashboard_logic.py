"""Pure data-loading, inference, filtering, and analytics logic for the Streamlit dashboard."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import load_config, resolve_path
from src.features.build_features import get_model_input_columns
from src.models.evaluate_classification import compute_binary_metrics


def load_json_report(report_path: Path) -> dict[str, Any]:
    """Read a UTF-8 JSON report file from disk."""
    if not report_path.is_file():
        raise FileNotFoundError(f"Report file not found: {report_path}")
    return json.loads(report_path.read_text(encoding="utf-8"))


@st.cache_data(ttl="1h")
def load_app_config() -> dict[str, Any]:
    """Load centralized YAML configuration."""
    return load_config()


@st.cache_data(ttl="1h")
def load_dashboard_dataframe() -> pd.DataFrame:
    """Load the unified 89,725-track dashboard dataset."""
    cfg = load_config()
    path = (
        resolve_path(cfg["data"]["processed_dir"])
        / cfg["data"].get("dashboard_data_filename", "spotify_dashboard_data.csv")
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"Unified dashboard dataset not found at {path}. "
            "Run 'python -m src.pipeline --stage dashboard_data' first."
        )
    return pd.read_csv(path)


@st.cache_data(ttl="1h")
def load_all_reports() -> dict[str, dict[str, Any]]:
    """Load all pipeline JSON reports used across dashboard views."""
    cfg = load_config()
    reports_dir = resolve_path(cfg["outputs"]["reports_dir"])
    return {
        "raw": load_json_report(reports_dir / cfg["data"]["validation_report_filename"]),
        "cleaning": load_json_report(reports_dir / cfg["data"]["cleaning_report_filename"]),
        "eda": load_json_report(reports_dir / cfg["eda"]["summary_filename"]),
        "features": load_json_report(reports_dir / cfg["data"]["feature_report_filename"]),
        "classification": load_json_report(
            reports_dir / cfg["classification"]["metrics_report_filename"]
        ),
        "clustering": load_json_report(
            reports_dir / cfg["clustering"]["metrics_report_filename"]
        ),
        "association_rules": load_json_report(
            reports_dir / cfg["association_rules"]["summary_filename"]
        ),
    }


@st.cache_data(ttl="1h")
def load_rules_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load full general and Hit-targeted association rules CSV tables if present."""
    cfg = load_config()
    reports_dir = resolve_path(cfg["outputs"]["reports_dir"])
    ar_cfg = cfg["association_rules"]

    gen_path = reports_dir / ar_cfg.get("rules_filename", "association_rules.csv")
    hit_path = reports_dir / ar_cfg.get("hit_rules_filename", "hit_association_rules.csv")

    gen_df = pd.read_csv(gen_path) if gen_path.is_file() else pd.DataFrame()
    hit_df = pd.read_csv(hit_path) if hit_path.is_file() else pd.DataFrame()
    return gen_df, hit_df


@st.cache_resource(max_entries=2)
def load_trained_models() -> tuple[Any, Any]:
    """Load trained classification and clustering joblib pipelines."""
    cfg = load_config()
    models_dir = resolve_path(cfg["outputs"]["models_dir"])
    clf_path = models_dir / cfg["classification"]["model_filename"]
    clust_path = models_dir / cfg["clustering"]["model_filename"]

    if not clf_path.is_file():
        raise FileNotFoundError(f"Classification model not found: {clf_path}")
    if not clust_path.is_file():
        raise FileNotFoundError(f"Clustering model not found: {clust_path}")

    return joblib.load(clf_path), joblib.load(clust_path)


def build_prediction_input_row(
    raw_inputs: dict[str, Any],
    config: dict[str, Any],
) -> pd.DataFrame:
    """Compute engineered domain features and return a 1-row DataFrame matching model inputs."""
    instrumental_threshold = float(config["features"].get("instrumental_threshold", 0.5))

    energy = float(raw_inputs["energy"])
    danceability = float(raw_inputs["danceability"])
    valence = float(raw_inputs["valence"])
    instrumentalness = float(raw_inputs["instrumentalness"])
    artist_count = max(1, int(raw_inputs["artist_count"]))

    row: dict[str, Any] = {
        "danceability": danceability,
        "energy": energy,
        "loudness": float(raw_inputs["loudness"]),
        "speechiness": float(raw_inputs["speechiness"]),
        "acousticness": float(raw_inputs["acousticness"]),
        "instrumentalness": instrumentalness,
        "liveness": float(raw_inputs["liveness"]),
        "valence": valence,
        "tempo": float(raw_inputs["tempo"]),
        "duration_min": float(raw_inputs["duration_min"]),
        "artist_count": artist_count,
        "energy_danceability": round(energy * danceability, 6),
        "mood_intensity": round(energy * valence, 6),
        "mode": int(raw_inputs["mode"]),
        "explicit": int(raw_inputs["explicit"]),
        "is_collab": int(artist_count >= 2),
        "is_instrumental": int(instrumentalness > instrumental_threshold),
        "key": int(raw_inputs["key"]),
        "time_signature": int(raw_inputs["time_signature"]),
        "track_genre": str(raw_inputs["track_genre"]).strip().lower(),
    }

    num_cols, bin_cols, cat_cols = get_model_input_columns(config)
    ordered_cols = num_cols + bin_cols + cat_cols
    return pd.DataFrame([row])[ordered_cols]


def predict_hit_and_cluster(
    input_df: pd.DataFrame,
    hit_model: Any,
    cluster_model: Any,
    config: dict[str, Any],
    threshold: float,
    cluster_profiles: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run live inference for Hit probability, binary Hit class, and cluster persona."""
    hit_prob = float(hit_model.predict_proba(input_df)[:, 1][0])
    predicted_hit = int(hit_prob >= threshold)

    cluster_cols = list(config["clustering"]["features"])
    cluster_id = int(cluster_model.predict(input_df[cluster_cols])[0])

    profile_lookup = {int(item["cluster"]): item for item in cluster_profiles}
    matched_profile = profile_lookup.get(cluster_id, {})

    return {
        "hit_probability": round(hit_prob, 4),
        "hit_probability_pct": round(hit_prob * 100.0, 2),
        "predicted_hit": predicted_hit,
        "predicted_label": "Hit" if predicted_hit == 1 else "Not Hit",
        "threshold": round(float(threshold), 4),
        "cluster_id": cluster_id,
        "cluster_label": str(matched_profile.get("cluster_label", f"Cluster {cluster_id}")),
        "cluster_hit_rate_pct": float(matched_profile.get("hit_rate_pct", 0.0)),
        "cluster_top_genres": str(matched_profile.get("top_genres", "")),
        "cluster_profile": matched_profile,
    }


def find_similar_tracks(
    input_df: pd.DataFrame,
    dashboard_df: pd.DataFrame,
    cluster_model: Any,
    feature_cols: list[str],
    top_k: int = 5,
) -> pd.DataFrame:
    """Find top-k nearest real Spotify tracks in standardized audio feature space."""
    scaler = cluster_model.named_steps["scaler"]
    query_vec = scaler.transform(input_df[feature_cols])[0]
    catalog_mat = scaler.transform(dashboard_df[feature_cols])

    distances = np.linalg.norm(catalog_mat - query_vec, axis=1)
    k = min(top_k, len(dashboard_df))
    nearest_idx = np.argpartition(distances, k - 1)[:k]
    nearest_idx = nearest_idx[np.argsort(distances[nearest_idx])]

    cols = [
        c
        for c in [
            "track_name",
            "artists",
            "track_genre",
            "popularity",
            "is_hit",
            "cluster_label",
            "danceability",
            "energy",
            "loudness",
            "tempo",
        ]
        if c in dashboard_df.columns
    ]
    result = dashboard_df.iloc[nearest_idx][cols].copy().reset_index(drop=True)
    nearest_dist = distances[nearest_idx]
    result["distance"] = np.round(nearest_dist, 4)
    result["similarity_pct"] = np.round(100.0 / (1.0 + nearest_dist), 2)
    return result


def compute_threshold_metrics(
    dashboard_df: pd.DataFrame,
    threshold: float,
    split_filter: str = "test",
) -> dict[str, Any]:
    """Recompute classification metrics and confusion matrix on selected split at threshold."""
    if split_filter in ("train", "test"):
        subset = dashboard_df.loc[dashboard_df["split"] == split_filter]
    else:
        subset = dashboard_df
    return compute_binary_metrics(
        subset["is_hit"].to_numpy(),
        subset["hit_probability"].to_numpy(),
        threshold=threshold,
    )


def filter_association_rules(
    rules_df: pd.DataFrame,
    min_support: float = 0.0,
    min_confidence: float = 0.0,
    min_lift: float = 1.0,
    keyword: str = "",
) -> pd.DataFrame:
    """Filter association rules DataFrame by metric thresholds and optional substring search."""
    if rules_df.empty:
        return rules_df.copy()

    mask = (
        (rules_df["support"] >= min_support)
        & (rules_df["confidence"] >= min_confidence)
        & (rules_df["lift"] >= min_lift)
    )
    cleaned_kw = keyword.strip().lower()
    if cleaned_kw:
        ant_match = rules_df["antecedents"].astype(str).str.lower().str.contains(cleaned_kw, regex=False)
        con_match = rules_df["consequents"].astype(str).str.lower().str.contains(cleaned_kw, regex=False)
        mask = mask & (ant_match | con_match)

    return rules_df.loc[mask].sort_values(
        by=["lift", "confidence", "support"], ascending=[False, False, False]
    ).reset_index(drop=True)


def get_sample_track_presets(dashboard_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Select representative real tracks from the dataset for quick Hit Predictor demos."""
    presets: dict[str, dict[str, Any]] = {}
    specs = [
        ("Pop Hit tiêu biểu", (dashboard_df["track_genre"] == "pop") & (dashboard_df["is_hit"] == 1)),
        ("K-Pop Hit tiêu biểu", (dashboard_df["track_genre"] == "k-pop") & (dashboard_df["is_hit"] == 1)),
        ("Acoustic nhẹ nhàng", (dashboard_df["track_genre"] == "acoustic") & (dashboard_df["is_hit"] == 0)),
        ("Nhạc không lời (Classical)", (dashboard_df["track_genre"] == "classical") & (dashboard_df["instrumentalness"] > 0.7)),
        ("Thu âm trực tiếp (Live)", dashboard_df["liveness"] > 0.75),
    ]
    for label, cond in specs:
        sub = dashboard_df.loc[cond]
        if sub.empty:
            continue
        row = sub.sort_values("popularity", ascending=False).iloc[0]
        presets[f"{label} - {row['track_name']} ({row['artists']})"] = {
            "track_genre": str(row["track_genre"]),
            "artist_count": int(row.get("artist_count", 1)),
            "explicit": int(row["explicit"]),
            "key": int(row["key"]),
            "mode": int(row["mode"]),
            "time_signature": int(row.get("time_signature", 4)),
            "duration_min": float(row["duration_min"]),
            "danceability": float(row["danceability"]),
            "energy": float(row["energy"]),
            "loudness": float(row["loudness"]),
            "speechiness": float(row["speechiness"]),
            "acousticness": float(row["acousticness"]),
            "instrumentalness": float(row["instrumentalness"]),
            "liveness": float(row["liveness"]),
            "valence": float(row["valence"]),
            "tempo": float(row["tempo"]),
        }
    return presets
