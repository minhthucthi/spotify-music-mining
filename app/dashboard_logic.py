"""Pure data-loading, inference, filtering, and analytics logic for the Streamlit dashboard."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import load_config, resolve_path
from src.features.build_features import (
    get_all_model_input_columns,
    get_multilabel_genre_column,
)
from src.models.evaluate_classification import compute_binary_metrics


def load_json_report(report_path: Path) -> dict[str, Any]:
    """Read a UTF-8 JSON report file from disk."""
    if not report_path.is_file():
        raise FileNotFoundError(f"Report file not found: {report_path}")
    return json.loads(report_path.read_text(encoding="utf-8"))


def check_required_artifacts(
    config: dict[str, Any] | None = None,
    require_models: bool = False,
) -> list[str]:
    """Return human-readable paths for any missing pipeline artifacts needed by a page."""
    cfg = config if config is not None else load_config()
    reports_dir = resolve_path(cfg["outputs"]["reports_dir"])
    proc_dir = resolve_path(cfg["data"]["processed_dir"])
    models_dir = resolve_path(cfg["outputs"]["models_dir"])

    required_paths: list[Path] = [
        proc_dir / cfg["data"].get("dashboard_data_filename", "spotify_dashboard_data.csv"),
        reports_dir / cfg["data"]["validation_report_filename"],
        reports_dir / cfg["data"]["cleaning_report_filename"],
        reports_dir / cfg["eda"]["summary_filename"],
        reports_dir / cfg["data"]["feature_report_filename"],
        reports_dir / cfg["classification"]["metrics_report_filename"],
        reports_dir / cfg["clustering"]["metrics_report_filename"],
        reports_dir / cfg["association_rules"]["summary_filename"],
    ]
    if require_models:
        required_paths.extend(
            [
                models_dir / cfg["classification"]["model_filename"],
                models_dir / cfg["clustering"]["model_filename"],
            ]
        )

    return [str(p) for p in required_paths if not p.is_file()]


def ensure_artifacts_or_stop(require_models: bool = False) -> None:
    """Display a friendly setup guide and halt page rendering if pipeline outputs are missing."""
    missing = check_required_artifacts(require_models=require_models)
    if missing:
        st.error(
            "Chưa tìm thấy đầy đủ dữ liệu hoặc mô hình đã huấn luyện trên đĩa. "
            "Hãy chạy pipeline khai phá dữ liệu trước khi mở Dashboard."
        )
        st.code("python -m src.pipeline --stage all", language="bash")
        with st.expander("Danh sách tệp còn thiếu"):
            for item in missing:
                st.write(f"- `{item}`")
        st.stop()


@st.cache_data(ttl="1h")
def load_app_config() -> dict[str, Any]:
    """Load centralized YAML configuration."""
    return load_config()


@st.cache_data(ttl="1h")
def load_dashboard_dataframe() -> pd.DataFrame:
    """Load the unified Spotify dashboard dataset."""
    cfg = load_config()
    path = (
        resolve_path(cfg["data"]["processed_dir"])
        / cfg["data"].get("dashboard_data_filename", "spotify_dashboard_data.csv")
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"Unified dashboard dataset not found at {path}. "
            "Run 'python -m src.pipeline --stage all' first."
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
def load_pipeline_summary() -> dict[str, Any]:
    """Load optional pipeline_run_summary.json containing PCA variance metadata."""
    cfg = load_config()
    summary_path = (
        resolve_path(cfg["outputs"]["reports_dir"])
        / cfg["data"].get("pipeline_summary_filename", "pipeline_run_summary.json")
    )
    if not summary_path.is_file():
        return {}
    return load_json_report(summary_path)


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


def _transform_cluster_features(
    df_features: pd.DataFrame,
    cluster_model: Any,
    feature_cols: list[str],
) -> np.ndarray:
    """Apply clustering preprocessing steps (optional IQRClipper + StandardScaler)."""
    X: Any = df_features[feature_cols]
    named_steps = getattr(cluster_model, "named_steps", {})
    if "iqr_clip" in named_steps:
        X = named_steps["iqr_clip"].transform(X)
    if "scaler" in named_steps:
        X = named_steps["scaler"].transform(X)
    return np.asarray(X, dtype=float)


@st.cache_data(ttl="1h")
def get_standardized_catalog_matrix(
    _dashboard_df: pd.DataFrame,
    _cluster_model: Any,
    feature_cols: tuple[str, ...],
    cache_key: str,
) -> np.ndarray:
    """Cache the standardized audio feature matrix of the full catalog for fast similarity search."""
    _ = cache_key  # Included explicitly in cache key to prevent collisions across datasets
    return _transform_cluster_features(_dashboard_df, _cluster_model, list(feature_cols))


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
    tempo = float(raw_inputs["tempo"])
    artist_count = max(1, int(raw_inputs["artist_count"]))
    primary_genre = str(raw_inputs["track_genre"]).strip().lower()

    # Build multi-label all_genres string when secondary genres or explicit all_genres are provided
    raw_all_genres = raw_inputs.get("all_genres")
    secondary_genres = raw_inputs.get("secondary_genres", [])
    tokens: set[str] = set()
    if primary_genre:
        tokens.add(primary_genre)
    if isinstance(raw_all_genres, str) and raw_all_genres.strip():
        tokens.update(t.strip().lower() for t in raw_all_genres.split(";") if t.strip())
    elif isinstance(raw_all_genres, (list, tuple, set)):
        tokens.update(str(t).strip().lower() for t in raw_all_genres if str(t).strip())
    if isinstance(secondary_genres, (list, tuple, set)):
        tokens.update(str(t).strip().lower() for t in secondary_genres if str(t).strip())
    all_genres_str = ";".join(sorted(tokens)) if tokens else primary_genre

    row: dict[str, Any] = {
        "danceability": danceability,
        "energy": energy,
        "loudness": float(raw_inputs["loudness"]),
        "speechiness": float(raw_inputs["speechiness"]),
        "acousticness": float(raw_inputs["acousticness"]),
        "instrumentalness": instrumentalness,
        "liveness": float(raw_inputs["liveness"]),
        "valence": valence,
        "tempo": tempo,
        "duration_min": float(raw_inputs["duration_min"]),
        "artist_count": artist_count,
        "energy_danceability": round(energy * danceability, 6),
        "mood_intensity": round(energy * valence, 6),
        "mode": int(raw_inputs["mode"]),
        "explicit": int(raw_inputs["explicit"]),
        "is_collab": int(artist_count >= 2),
        "is_instrumental": int(instrumentalness > instrumental_threshold),
        "is_zero_tempo": int(tempo <= 0.0),
        "key": int(raw_inputs["key"]),
        "time_signature": int(raw_inputs["time_signature"]),
        "track_genre": primary_genre,
    }
    multilabel_col = get_multilabel_genre_column(config)
    if multilabel_col:
        row[multilabel_col] = all_genres_str

    ordered_cols = get_all_model_input_columns(config, include_genre=True)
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
    catalog_mat: np.ndarray | None = None,
) -> pd.DataFrame:
    """Find top-k nearest real Spotify tracks in standardized audio feature space."""
    query_vec = _transform_cluster_features(input_df, cluster_model, feature_cols)[0]
    if catalog_mat is None:
        catalog_mat = _transform_cluster_features(dashboard_df, cluster_model, feature_cols)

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


def format_p_value(value: Any) -> str:
    """Format statistical p-values cleanly using scientific notation for very small values."""
    if value is None or pd.isna(value):
        return "n/a"
    p = float(value)
    if p == 0.0:
        return "< 1e-300"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def format_significance_level(value: Any) -> str:
    """Map a p-value to a compact statistical significance label."""
    if value is None or pd.isna(value):
        return "n/a"
    p = float(value)
    if p < 0.001:
        return "p < 0.001"
    if p < 0.01:
        return "p < 0.01"
    if p < 0.05:
        return "p < 0.05"
    return "ns"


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
        primary_g = str(row["track_genre"]).strip().lower()
        all_g_raw = str(row["all_genres"]).strip().lower() if "all_genres" in row and pd.notna(row["all_genres"]) else primary_g
        secondary_g = [g for g in all_g_raw.split(";") if g and g != primary_g]
        presets[f"{label} - {row['track_name']} ({row['artists']})"] = {
            "track_genre": primary_g,
            "secondary_genres": secondary_g,
            "all_genres": all_g_raw,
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
