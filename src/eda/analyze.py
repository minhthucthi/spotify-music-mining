"""Exploratory data analysis, statistical tests, and visualization generation."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.config import load_config, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _safe_round(value: Any, decimals: int = 4) -> float | None:
    """Round numeric value safely, returning None when NaN or infinite."""
    if value is None or pd.isna(value) or not np.isfinite(float(value)):
        return None
    return round(float(value), decimals)


def _significance_label(p_value: float | None) -> str:
    """Format Mann-Whitney U p-value into concise academic significance label."""
    if p_value is None:
        return "n/a"
    if p_value < 0.001:
        return "p < 0.001"
    if p_value < 0.01:
        return "p < 0.01"
    if p_value < 0.05:
        return "p < 0.05"
    return "ns"


def compute_descriptive_stats(
    df: pd.DataFrame,
    columns: list[str],
) -> dict[str, dict[str, float | int | None]]:
    """Compute descriptive statistics (location, spread, quartiles, shape) per numeric column."""
    stats_dict: dict[str, dict[str, float | int | None]] = {}

    for col in columns:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        stats_dict[col] = {
            "count": int(series.count()),
            "mean": _safe_round(series.mean()),
            "std": _safe_round(series.std(ddof=1)) if len(series) > 1 else 0.0,
            "min": _safe_round(series.min()),
            "q25": _safe_round(series.quantile(0.25)),
            "median": _safe_round(series.median()),
            "q75": _safe_round(series.quantile(0.75)),
            "max": _safe_round(series.max()),
            "skewness": _safe_round(series.skew()) if len(series) > 2 else 0.0,
            "kurtosis": _safe_round(series.kurtosis()) if len(series) > 3 else 0.0,
        }

    return stats_dict


def compute_correlations(
    df: pd.DataFrame,
    columns: list[str],
    target_col: str = "popularity",
) -> dict[str, Any]:
    """Compute Pearson and Spearman correlation matrices and sorted target correlations."""
    present = [col for col in columns if col in df.columns]
    if target_col in df.columns and target_col not in present:
        present.append(target_col)

    numeric_df = df[present].apply(pd.to_numeric, errors="coerce")

    result: dict[str, Any] = {}
    for method in ("pearson", "spearman"):
        corr_df = numeric_df.corr(method=method)
        matrix: dict[str, dict[str, float | None]] = {}
        for row_name in corr_df.index:
            matrix[str(row_name)] = {
                str(col_name): _safe_round(corr_df.loc[row_name, col_name])
                for col_name in corr_df.columns
            }

        target_corrs: dict[str, float | None] = {}
        if target_col in corr_df.columns:
            target_series = corr_df[target_col].drop(labels=[target_col], errors="ignore")
            sorted_pairs = sorted(
                target_series.items(),
                key=lambda item: abs(float(item[1])) if pd.notna(item[1]) else -1.0,
                reverse=True,
            )
            target_corrs = {str(k): _safe_round(v) for k, v in sorted_pairs}

        result[method] = {
            "matrix": matrix,
            "target_correlations": target_corrs,
        }

    return result


def analyze_zero_popularity(
    df: pd.DataFrame,
    audio_features: list[str],
    top_n: int = 10,
    min_tracks: int = 100,
) -> dict[str, Any]:
    """Analyze the popularity == 0 cohort and its impact on popularity correlations."""
    total_rows = int(len(df))
    if "popularity" not in df.columns or total_rows == 0:
        return {
            "zero_count": 0,
            "zero_pct": 0.0,
            "nonzero_count": total_rows,
            "nonzero_pct": 100.0 if total_rows > 0 else 0.0,
            "top_genres_by_zero_rate": [],
            "correlation_comparison_with_popularity": {},
        }

    is_zero = df["popularity"] == 0
    zero_count = int(is_zero.sum())
    nonzero_count = int((~is_zero).sum())

    top_genres_by_zero_rate: list[dict[str, Any]] = []
    if "track_genre" in df.columns:
        genre_stats = (
            df.assign(_is_zero=is_zero.astype(int))
            .groupby("track_genre", as_index=False)
            .agg(total_tracks=("popularity", "count"), zero_count=("_is_zero", "sum"))
        )
        genre_stats["zero_pct"] = (
            genre_stats["zero_count"] / genre_stats["total_tracks"] * 100.0
        ).round(2)

        eligible = genre_stats[genre_stats["total_tracks"] >= min_tracks]
        if eligible.empty:
            eligible = genre_stats

        eligible = eligible.sort_values(
            by=["zero_pct", "zero_count", "track_genre"],
            ascending=[False, False, True],
        ).head(top_n)

        for row in eligible.itertuples(index=False):
            top_genres_by_zero_rate.append(
                {
                    "genre": str(row.track_genre),
                    "total_tracks": int(row.total_tracks),
                    "zero_count": int(row.zero_count),
                    "zero_pct": float(row.zero_pct),
                }
            )

    compare_cols = [col for col in audio_features if col in df.columns]
    if "duration_min" in df.columns and "duration_min" not in compare_cols:
        compare_cols.append("duration_min")

    nonzero_df = df.loc[~is_zero]
    corr_comparison: dict[str, dict[str, float | None]] = {}
    for col in compare_cols:
        all_pearson = _safe_round(df[col].corr(df["popularity"], method="pearson"))
        all_spearman = _safe_round(df[col].corr(df["popularity"], method="spearman"))
        if len(nonzero_df) > 2:
            nz_pearson = _safe_round(
                nonzero_df[col].corr(nonzero_df["popularity"], method="pearson")
            )
            nz_spearman = _safe_round(
                nonzero_df[col].corr(nonzero_df["popularity"], method="spearman")
            )
        else:
            nz_pearson = None
            nz_spearman = None

        corr_comparison[col] = {
            "all_pearson": all_pearson,
            "nonzero_pearson": nz_pearson,
            "all_spearman": all_spearman,
            "nonzero_spearman": nz_spearman,
        }

    return {
        "zero_count": zero_count,
        "zero_pct": round((zero_count / total_rows) * 100.0, 2),
        "nonzero_count": nonzero_count,
        "nonzero_pct": round((nonzero_count / total_rows) * 100.0, 2),
        "top_genres_by_zero_rate": top_genres_by_zero_rate,
        "correlation_comparison_with_popularity": corr_comparison,
    }


def analyze_hit_groups(
    df: pd.DataFrame,
    features: list[str],
    primary_threshold: int = 60,
    comparison_thresholds: list[int] | None = None,
) -> dict[str, Any]:
    """Compare Hit vs Not Hit distributions across thresholds with Mann-Whitney U tests."""
    thresholds = list(comparison_thresholds) if comparison_thresholds else [60, 70]
    if primary_threshold not in thresholds:
        thresholds.insert(0, primary_threshold)

    total_rows = int(len(df))
    threshold_summary: dict[str, dict[str, Any]] = {}
    for thresh in thresholds:
        if "popularity" in df.columns and total_rows > 0:
            hit_count = int((df["popularity"] >= thresh).sum())
            not_hit_count = int(total_rows - hit_count)
            hit_rate_pct = round((hit_count / total_rows) * 100.0, 2)
        else:
            hit_count = 0
            not_hit_count = 0
            hit_rate_pct = 0.0
        threshold_summary[str(thresh)] = {
            "hit_count": hit_count,
            "not_hit_count": not_hit_count,
            "hit_rate_pct": hit_rate_pct,
        }

    mann_whitney_tests: dict[str, dict[str, Any]] = {}
    if "popularity" in df.columns and total_rows > 0:
        hit_mask = df["popularity"] >= primary_threshold
        hit_df = df.loc[hit_mask]
        not_hit_df = df.loc[~hit_mask]

        for col in features:
            if col not in df.columns:
                continue
            hit_vals = pd.to_numeric(hit_df[col], errors="coerce").dropna()
            not_hit_vals = pd.to_numeric(not_hit_df[col], errors="coerce").dropna()
            if hit_vals.empty or not_hit_vals.empty:
                continue

            u_stat, p_val = stats.mannwhitneyu(
                hit_vals, not_hit_vals, alternative="two-sided"
            )
            n1 = len(hit_vals)
            n2 = len(not_hit_vals)
            rank_biserial = (2.0 * float(u_stat)) / (n1 * n2) - 1.0

            mann_whitney_tests[col] = {
                "hit_mean": _safe_round(hit_vals.mean()),
                "not_hit_mean": _safe_round(not_hit_vals.mean()),
                "hit_median": _safe_round(hit_vals.median()),
                "not_hit_median": _safe_round(not_hit_vals.median()),
                "u_statistic": _safe_round(u_stat, 2),
                "p_value": float(p_val),
                "rank_biserial_corr": _safe_round(rank_biserial),
                "significant_0_05": bool(float(p_val) < 0.05),
            }

    return {
        "primary_threshold": primary_threshold,
        "threshold_summary": threshold_summary,
        "mann_whitney_tests": mann_whitney_tests,
    }


def analyze_genres(
    df: pd.DataFrame,
    hit_threshold: int = 60,
    top_n: int = 15,
    min_tracks: int = 100,
) -> dict[str, Any]:
    """Summarize track counts, mean popularity, hit rates by genre, and explicit flag."""
    result: dict[str, Any] = {
        "unique_genre_count": 0,
        "top_genres_by_count": [],
        "top_genres_by_hit_rate": [],
        "explicit_hit_rates": {},
    }

    if "track_genre" in df.columns and "popularity" in df.columns and not df.empty:
        is_hit = (df["popularity"] >= hit_threshold).astype(int)
        grouped = (
            df.assign(_is_hit=is_hit)
            .groupby("track_genre", as_index=False)
            .agg(
                track_count=("popularity", "count"),
                mean_popularity=("popularity", "mean"),
                hit_count=("_is_hit", "sum"),
            )
        )
        grouped["mean_popularity"] = grouped["mean_popularity"].round(2)
        grouped["hit_rate_pct"] = (
            grouped["hit_count"] / grouped["track_count"] * 100.0
        ).round(2)

        result["unique_genre_count"] = int(len(grouped))

        by_count = grouped.sort_values(
            by=["track_count", "mean_popularity", "track_genre"],
            ascending=[False, False, True],
        ).head(top_n)
        result["top_genres_by_count"] = [
            {
                "genre": str(r.track_genre),
                "track_count": int(r.track_count),
                "mean_popularity": float(r.mean_popularity),
                "hit_rate_pct": float(r.hit_rate_pct),
            }
            for r in by_count.itertuples(index=False)
        ]

        eligible = grouped[grouped["track_count"] >= min_tracks]
        if eligible.empty:
            eligible = grouped
        by_hit = eligible.sort_values(
            by=["hit_rate_pct", "mean_popularity", "track_genre"],
            ascending=[False, False, True],
        ).head(top_n)
        result["top_genres_by_hit_rate"] = [
            {
                "genre": str(r.track_genre),
                "track_count": int(r.track_count),
                "mean_popularity": float(r.mean_popularity),
                "hit_rate_pct": float(r.hit_rate_pct),
            }
            for r in by_hit.itertuples(index=False)
        ]

    if "explicit" in df.columns and "popularity" in df.columns and not df.empty:
        is_hit = (df["popularity"] >= hit_threshold).astype(int)
        exp_grouped = (
            df.assign(_is_hit=is_hit)
            .groupby("explicit", as_index=False)
            .agg(
                track_count=("popularity", "count"),
                mean_popularity=("popularity", "mean"),
                hit_count=("_is_hit", "sum"),
            )
        )
        explicit_stats: dict[str, dict[str, Any]] = {}
        for r in exp_grouped.itertuples(index=False):
            key = "explicit" if int(r.explicit) == 1 else "non_explicit"
            explicit_stats[key] = {
                "track_count": int(r.track_count),
                "mean_popularity": round(float(r.mean_popularity), 2),
                "hit_count": int(r.hit_count),
                "hit_rate_pct": round(float(r.hit_count / r.track_count * 100.0), 2),
            }
        result["explicit_hit_rates"] = explicit_stats

    if "all_genres" in df.columns and "popularity" in df.columns and not df.empty:
        is_hit = (df["popularity"] >= hit_threshold).astype(int)
        exploded = (
            df[["popularity", "all_genres"]]
            .assign(_is_hit=is_hit, _genre=df["all_genres"].fillna("").astype(str).str.split(";"))
            .explode("_genre")
        )
        exploded["_genre"] = exploded["_genre"].astype(str).str.strip().str.lower()
        exploded = exploded.loc[exploded["_genre"] != ""]

        ml_grouped = (
            exploded.groupby("_genre", as_index=False)
            .agg(
                track_count=("popularity", "count"),
                mean_popularity=("popularity", "mean"),
                hit_count=("_is_hit", "sum"),
            )
            .rename(columns={"_genre": "genre"})
        )
        ml_grouped["mean_popularity"] = ml_grouped["mean_popularity"].round(2)
        ml_grouped["hit_rate_pct"] = (
            ml_grouped["hit_count"] / ml_grouped["track_count"] * 100.0
        ).round(2)

        ml_eligible = ml_grouped[ml_grouped["track_count"] >= min_tracks]
        if ml_eligible.empty:
            ml_eligible = ml_grouped

        ml_by_hit = ml_eligible.sort_values(
            by=["hit_rate_pct", "mean_popularity", "genre"],
            ascending=[False, False, True],
        ).head(top_n)

        # Quantify A-Z tie-breaking track loss when comparing exploded all_genres vs primary track_genre
        primary_counts = (
            df["track_genre"].value_counts().to_dict() if "track_genre" in df.columns else {}
        )
        loss_df = ml_grouped[["genre", "track_count", "hit_rate_pct"]].copy()
        loss_df["primary_track_count"] = loss_df["genre"].map(primary_counts).fillna(0).astype(int)
        loss_df["lost_to_alphabetical_dedup"] = (
            loss_df["track_count"] - loss_df["primary_track_count"]
        )
        loss_top = loss_df.sort_values(
            by=["lost_to_alphabetical_dedup", "genre"], ascending=[False, True]
        ).head(10)

        multi_count = (
            int((df["genre_count"] > 1).sum())
            if "genre_count" in df.columns
            else int(df["all_genres"].astype(str).str.contains(";", regex=False).sum())
        )
        result["multi_label_genre_analysis"] = {
            "unique_all_genres_count": int(len(ml_grouped)),
            "multi_genre_track_count": multi_count,
            "multi_genre_track_pct": round((multi_count / len(df)) * 100.0, 2),
            "top_genres_by_hit_rate_multilabel": [
                {
                    "genre": str(r.genre),
                    "track_count": int(r.track_count),
                    "mean_popularity": float(r.mean_popularity),
                    "hit_rate_pct": float(r.hit_rate_pct),
                }
                for r in ml_by_hit.itertuples(index=False)
            ],
            "top_genres_affected_by_dedup": [
                {
                    "genre": str(r.genre),
                    "multilabel_track_count": int(r.track_count),
                    "primary_track_count": int(r.primary_track_count),
                    "lost_to_alphabetical_dedup": int(r.lost_to_alphabetical_dedup),
                    "multilabel_hit_rate_pct": float(r.hit_rate_pct),
                }
                for r in loss_top.itertuples(index=False)
            ],
        }

    return result


def generate_eda_figures(
    df: pd.DataFrame,
    summary: dict[str, Any],
    figures_dir: Path,
    audio_features: list[str],
    hit_threshold: int = 60,
    dpi: int = 150,
) -> list[Path]:
    """Generate and save 5 publication-quality EDA figures with academic English labels."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    saved_paths: list[Path] = []

    # 1. Popularity distribution and zero-popularity genres
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(
        df["popularity"],
        bins=40,
        kde=True,
        ax=axes[0],
        color="#2b6cb0",
        edgecolor="white",
    )
    axes[0].axvline(
        hit_threshold,
        color="#d97706",
        linestyle="--",
        linewidth=1.8,
        label=f"Hit threshold ({hit_threshold})",
    )
    axes[0].axvline(
        70,
        color="#dc2626",
        linestyle=":",
        linewidth=1.8,
        label="Strict threshold (70)",
    )
    zero_info = summary.get("zero_popularity_analysis", {})
    axes[0].text(
        0.97,
        0.82,
        f"Popularity = 0:\n{zero_info.get('zero_count', 0):,} tracks ({zero_info.get('zero_pct', 0):.2f}%)",
        transform=axes[0].transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    axes[0].set_title("Track Popularity Distribution", fontweight="bold")
    axes[0].set_xlabel("Popularity (0 - 100)")
    axes[0].set_ylabel("Track Count")
    axes[0].legend(loc="upper right")

    zero_genres = zero_info.get("top_genres_by_zero_rate", [])
    if zero_genres:
        labels = [item["genre"] for item in reversed(zero_genres)]
        values = [item["zero_pct"] for item in reversed(zero_genres)]
        axes[1].barh(labels, values, color="#475569")
        axes[1].set_title("Top Genres by Zero-Popularity Share", fontweight="bold")
        axes[1].set_xlabel("Zero-Popularity Share (%)")
        axes[1].set_ylabel("Track Genre")
    else:
        axes[1].set_visible(False)

    plt.tight_layout()
    p1 = out_dir / "eda_popularity_distribution.png"
    fig.savefig(p1, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Univariate audio feature distributions
    dist_cols = [c for c in audio_features if c in df.columns]
    if "duration_min" in df.columns and "duration_min" not in dist_cols:
        dist_cols.append("duration_min")

    n_cols = 4
    n_rows = int(np.ceil(len(dist_cols) / n_cols)) if dist_cols else 1
    fig, axes_grid = plt.subplots(n_rows, n_cols, figsize=(16, 3.6 * n_rows))
    axes_flat = np.atleast_1d(axes_grid).ravel()

    for idx, col in enumerate(dist_cols):
        ax = axes_flat[idx]
        sns.histplot(df[col], bins=30, kde=True, ax=ax, color="#0f766e", edgecolor="white")
        ax.set_title(col.replace("_", " ").title(), fontweight="bold", fontsize=10)
        ax.set_xlabel(col)
        ax.set_ylabel("Count")

    for idx in range(len(dist_cols), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle("Audio Feature Univariate Distributions", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    p2 = out_dir / "eda_audio_distributions.png"
    fig.savefig(p2, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Pearson vs Spearman correlation heatmaps
    corr_cols = [c for c in audio_features if c in df.columns]
    if "duration_min" in df.columns:
        corr_cols.append("duration_min")
    if "popularity" in df.columns:
        corr_cols.append("popularity")

    fig, axes = plt.subplots(1, 2, figsize=(18, 7.5))
    pearson_df = df[corr_cols].corr(method="pearson")
    spearman_df = df[corr_cols].corr(method="spearman")

    sns.heatmap(
        pearson_df,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        annot_kws={"size": 7.5},
        ax=axes[0],
    )
    axes[0].set_title("Pearson Linear Correlation Matrix", fontweight="bold")

    sns.heatmap(
        spearman_df,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        annot_kws={"size": 7.5},
        ax=axes[1],
    )
    axes[1].set_title("Spearman Rank Correlation Matrix", fontweight="bold")

    plt.tight_layout()
    p3 = out_dir / "eda_correlation_heatmaps.png"
    fig.savefig(p3, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Genre analysis (Track count & Hit rate)
    genre_info = summary.get("genre_analysis", {})
    by_count = genre_info.get("top_genres_by_count", [])
    by_hit = genre_info.get("top_genres_by_hit_rate", [])

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    if by_count:
        axes[0].barh(
            [item["genre"] for item in reversed(by_count)],
            [item["track_count"] for item in reversed(by_count)],
            color="#1d4ed8",
        )
        axes[0].set_title("Top Genres by Track Count", fontweight="bold")
        axes[0].set_xlabel("Track Count")
        axes[0].set_ylabel("Track Genre")
    else:
        axes[0].set_visible(False)

    if by_hit:
        axes[1].barh(
            [item["genre"] for item in reversed(by_hit)],
            [item["hit_rate_pct"] for item in reversed(by_hit)],
            color="#047857",
        )
        axes[1].set_title(
            f"Top Genres by Hit Rate (Popularity >= {hit_threshold})", fontweight="bold"
        )
        axes[1].set_xlabel("Hit Rate (%)")
        axes[1].set_ylabel("Track Genre")
    else:
        axes[1].set_visible(False)

    plt.tight_layout()
    p4 = out_dir / "eda_genre_analysis.png"
    fig.savefig(p4, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Hit vs Not Hit boxplot comparisons with Mann-Whitney U significance
    hit_tests = summary.get("hit_analysis", {}).get("mann_whitney_tests", {})
    plot_df = df.copy()
    hit_col_label = f"Hit (>={hit_threshold})"
    nonhit_col_label = f"Not Hit (<{hit_threshold})"
    plot_df["_hit_group"] = np.where(
        plot_df["popularity"] >= hit_threshold, hit_col_label, nonhit_col_label
    )

    fig, axes_grid = plt.subplots(n_rows, n_cols, figsize=(16, 3.8 * n_rows))
    axes_flat = np.atleast_1d(axes_grid).ravel()

    palette = {nonhit_col_label: "#94a3b8", hit_col_label: "#2563eb"}
    for idx, col in enumerate(dist_cols):
        ax = axes_flat[idx]
        sns.boxplot(
            data=plot_df,
            x="_hit_group",
            y=col,
            hue="_hit_group",
            order=[nonhit_col_label, hit_col_label],
            palette=palette,
            showfliers=False,
            legend=False,
            ax=ax,
        )
        p_val = hit_tests.get(col, {}).get("p_value")
        sig = _significance_label(p_val)
        ax.set_title(f"{col.replace('_', ' ').title()} ({sig})", fontweight="bold", fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel(col)

    for idx in range(len(dist_cols), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle(
        f"Audio Features: Hit (>= {hit_threshold}) vs Not Hit Comparison",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    p5 = out_dir / "eda_hit_vs_nonhit_comparison.png"
    fig.savefig(p5, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p5)

    return saved_paths


def save_eda_summary(summary: dict[str, Any], output_path: Path) -> Path:
    """Persist EDA summary dictionary to a formatted JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
    return path


def run_eda_pipeline(
    config: dict[str, Any] | None = None,
    input_csv: Path | None = None,
    generate_plots: bool = True,
    save_summary: bool = True,
) -> dict[str, Any]:
    """Run full statistical EDA and figure export on the cleaned Spotify dataset."""
    cfg = config if config is not None else load_config()
    data_cfg = cfg["data"]
    features_cfg = cfg["features"]
    eda_cfg = cfg.get("eda", {})
    clf_cfg = cfg.get("classification", {})
    outputs_cfg = cfg["outputs"]

    source_path = (
        Path(input_csv)
        if input_csv is not None
        else resolve_path(data_cfg["interim_dir"]) / data_cfg["cleaned_filename"]
    )
    if not source_path.is_file():
        raise FileNotFoundError(f"Cleaned dataset CSV not found: {source_path}")

    logger.info("Loading cleaned dataset for EDA: %s", source_path)
    df = pd.read_csv(source_path)

    audio_features = list(features_cfg.get("audio_features", []))
    numeric_cols = list(
        dict.fromkeys(audio_features + ["popularity", "duration_ms", "duration_min"])
    )
    primary_threshold = int(clf_cfg.get("hit_popularity_threshold", 60))
    comparison_thresholds = list(eda_cfg.get("comparison_hit_thresholds", [60, 70]))
    top_n_genres = int(eda_cfg.get("top_n_genres_plot", 15))
    min_tracks = int(eda_cfg.get("min_tracks_for_genre_hit_rate", 100))
    dpi = int(eda_cfg.get("figure_dpi", 150))

    descriptive_stats = compute_descriptive_stats(df, columns=numeric_cols)
    correlations = compute_correlations(df, columns=numeric_cols, target_col="popularity")
    zero_pop_analysis = analyze_zero_popularity(
        df, audio_features=audio_features, top_n=10, min_tracks=min_tracks
    )
    hit_analysis = analyze_hit_groups(
        df,
        features=audio_features + (["duration_min"] if "duration_min" in df.columns else []),
        primary_threshold=primary_threshold,
        comparison_thresholds=comparison_thresholds,
    )
    genre_analysis = analyze_genres(
        df,
        hit_threshold=primary_threshold,
        top_n=top_n_genres,
        min_tracks=min_tracks,
    )

    summary: dict[str, Any] = {
        "dataset": {
            "row_count": int(len(df)),
            "column_count": int(df.shape[1]),
            "unique_genres": genre_analysis["unique_genre_count"],
        },
        "descriptive_stats": descriptive_stats,
        "correlations": correlations,
        "zero_popularity_analysis": zero_pop_analysis,
        "hit_analysis": hit_analysis,
        "genre_analysis": genre_analysis,
        "generated_figures": [],
    }

    if generate_plots:
        figures_dir = resolve_path(outputs_cfg["figures_dir"])
        figure_paths = generate_eda_figures(
            df=df,
            summary=summary,
            figures_dir=figures_dir,
            audio_features=audio_features,
            hit_threshold=primary_threshold,
            dpi=dpi,
        )
        summary["generated_figures"] = [path.name for path in figure_paths]
        logger.info("Generated %d EDA figures in %s", len(figure_paths), figures_dir)

    if save_summary:
        summary_filename = eda_cfg.get("summary_filename", "eda_summary.json")
        summary_path = resolve_path(outputs_cfg["reports_dir"]) / summary_filename
        save_eda_summary(summary, summary_path)
        logger.info("Saved EDA summary report to %s", summary_path)

    primary_stats = hit_analysis["threshold_summary"].get(str(primary_threshold), {})
    logger.info(
        "EDA complete: rows=%d, genres=%d, hit_threshold=%d, hit_rate=%.2f%%, zero_pop=%.2f%%",
        summary["dataset"]["row_count"],
        summary["dataset"]["unique_genres"],
        primary_threshold,
        primary_stats.get("hit_rate_pct", 0.0),
        zero_pop_analysis["zero_pct"],
    )

    return summary


def main() -> None:
    """CLI entrypoint for exploratory data analysis."""
    parser = argparse.ArgumentParser(
        description="Run exploratory data analysis on cleaned Spotify tracks."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Optional path to cleaned CSV (defaults to config data.interim_dir/cleaned_filename).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PNG figure files.",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Skip saving the JSON EDA summary report.",
    )
    args = parser.parse_args()

    run_eda_pipeline(
        input_csv=args.input_csv,
        generate_plots=not args.no_plots,
        save_summary=not args.no_summary,
    )


if __name__ == "__main__":
    main()
