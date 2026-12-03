"""Unsupervised clustering analysis, algorithm comparison, profiling, and plots."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import load_config, resolve_path
from src.features.build_features import IQRClipper
from src.utils.logger import get_logger

logger = get_logger(__name__)

_FEATURE_TRAIT_LABELS: dict[str, tuple[str, str]] = {
    "energy": ("High-Energy", "Low-Energy"),
    "loudness": ("Loud", "Soft"),
    "danceability": ("Danceable", "Less Danceable"),
    "valence": ("Upbeat", "Melancholic"),
    "acousticness": ("Acoustic", "Electronic"),
    "instrumentalness": ("Instrumental", "Vocal-Driven"),
    "speechiness": ("Speech-Heavy", "Minimal Speech"),
    "liveness": ("Live-Like", "Studio"),
    "tempo": ("Fast-Tempo", "Slow-Tempo"),
}


def evaluate_kmeans_range(
    X_scaled: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    k_select_min: int = 4,
    k_select_max: int = 6,
    n_init: int = 10,
    silhouette_sample_size: int = 10000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Evaluate K-Means across K=k_min..k_max and select optimal K in interpretable bounds."""
    n_samples = len(X_scaled)
    eff_sample = min(silhouette_sample_size, n_samples) if silhouette_sample_size else None

    k_records: list[dict[str, Any]] = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=n_init, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        sil = float(
            silhouette_score(
                X_scaled,
                labels,
                sample_size=eff_sample if eff_sample and eff_sample < n_samples else None,
                random_state=random_state,
            )
        )
        ch = float(calinski_harabasz_score(X_scaled, labels))
        db = float(davies_bouldin_score(X_scaled, labels))
        k_records.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 2),
                "silhouette": round(sil, 4),
                "calinski_harabasz": round(ch, 2),
                "davies_bouldin": round(db, 4),
            }
        )

    global_best = max(k_records, key=lambda rec: rec["silhouette"])

    sel_low = max(k_min, k_select_min)
    sel_high = min(k_max, k_select_max)
    eligible = [rec for rec in k_records if sel_low <= rec["k"] <= sel_high]
    if not eligible:
        eligible = k_records

    selected = max(eligible, key=lambda rec: rec["silhouette"])
    higher_k_candidates = [rec for rec in k_records if rec["k"] > sel_high and rec["silhouette"] > selected["silhouette"]]
    if higher_k_candidates:
        best_higher = max(higher_k_candidates, key=lambda rec: rec["silhouette"])
        selection_rationale = (
            f"Selected K={selected['k']} as optimal within interpretable bounds [{sel_low}..{sel_high}] "
            f"(Silhouette={selected['silhouette']:.4f}, DB={selected['davies_bouldin']:.4f}); "
            f"K={best_higher['k']} shows slightly higher Silhouette ({best_higher['silhouette']:.4f}) "
            "but adds cluster fragmentation with marginal gain."
        )
    else:
        selection_rationale = (
            f"Selected K={selected['k']} maximizing Silhouette ({selected['silhouette']:.4f}) "
            f"within interpretable bounds [{sel_low}..{sel_high}]."
        )

    return {
        "k_min": int(k_min),
        "k_max": int(k_max),
        "k_select_min": int(sel_low),
        "k_select_max": int(sel_high),
        "global_best_k_by_silhouette": int(global_best["k"]),
        "global_best_silhouette": float(global_best["silhouette"]),
        "selected_k": int(selected["k"]),
        "selected_k_metrics": selected,
        "selection_rationale": selection_rationale,
        "k_evaluations": k_records,
    }


def build_clustering_pipeline(
    n_clusters: int,
    n_init: int = 10,
    random_state: int = 42,
    clip_columns: list[str] | None = None,
    iqr_multiplier: float = 1.5,
) -> Pipeline:
    """Build a reusable IQRClipper + StandardScaler + KMeans pipeline for clustering new tracks."""
    clip_cols = clip_columns if clip_columns is not None else ["loudness", "tempo"]
    return Pipeline(
        steps=[
            (
                "iqr_clip",
                IQRClipper(
                    clip_columns=clip_cols,
                    multiplier=iqr_multiplier,
                    zero_as_missing_columns=("tempo",),
                ),
            ),
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=n_clusters, n_init=n_init, random_state=random_state)),
        ]
    )


def compare_clustering_algorithms(
    df: pd.DataFrame,
    feature_cols: list[str],
    n_clusters: int,
    sample_size: int = 10000,
    n_init: int = 10,
    random_state: int = 42,
    stratify_col: str = "is_hit",
) -> dict[str, Any]:
    """Benchmark K-Means against Agglomerative (Ward) and GMM on a stratified sample."""
    n_rows = len(df)
    if n_rows > sample_size:
        can_stratify = (
            stratify_col in df.columns
            and df[stratify_col].nunique() > 1
            and int(df[stratify_col].value_counts().min()) >= 2
        )
        if can_stratify:
            sample_df, _ = train_test_split(
                df,
                train_size=sample_size,
                stratify=df[stratify_col],
                random_state=random_state,
            )
        else:
            sample_df = df.sample(n=sample_size, random_state=random_state)
    else:
        sample_df = df.copy()

    X_sample_clipped = IQRClipper(
        clip_columns=[c for c in ("loudness", "tempo") if c in feature_cols],
        multiplier=1.5,
        zero_as_missing_columns=("tempo",),
    ).fit_transform(sample_df[feature_cols])
    X_sample = StandardScaler().fit_transform(X_sample_clipped)

    km = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=random_state)
    km_labels = km.fit_predict(X_sample)

    agg = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    agg_labels = agg.fit_predict(X_sample)

    gmm = GaussianMixture(n_components=n_clusters, random_state=random_state)
    gmm_labels = gmm.fit_predict(X_sample)

    algorithms: dict[str, Any] = {}
    for name, labels in [
        ("kmeans", km_labels),
        ("agglomerative_ward", agg_labels),
        ("gaussian_mixture", gmm_labels),
    ]:
        algorithms[name] = {
            "silhouette": round(float(silhouette_score(X_sample, labels)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(X_sample, labels)), 2),
            "davies_bouldin": round(float(davies_bouldin_score(X_sample, labels)), 4),
            "ari_vs_kmeans": round(float(adjusted_rand_score(km_labels, labels)), 4),
        }

    return {
        "n_clusters": int(n_clusters),
        "sample_size": int(len(sample_df)),
        "algorithms": algorithms,
    }


def assign_cluster_labels(
    profiles_df: pd.DataFrame,
    global_means: pd.Series,
    global_stds: pd.Series,
    feature_cols: list[str],
) -> dict[int, str]:
    """Generate interpretable English persona labels from standardized cluster centroids."""
    labels_map: dict[int, str] = {}
    used_labels: set[str] = set()

    for row in profiles_df.itertuples(index=False):
        cid = int(row.cluster)
        z_scores: dict[str, float] = {}
        for col in feature_cols:
            std_val = float(global_stds[col])
            z_scores[col] = (
                (float(getattr(row, col)) - float(global_means[col])) / std_val
                if std_val > 1e-12
                else 0.0
            )

        if z_scores.get("speechiness", 0.0) >= 1.5:
            base_label = "Spoken & Speech-Heavy"
        elif z_scores.get("liveness", 0.0) >= 1.5:
            base_label = "Live Performance"
        elif z_scores.get("instrumentalness", 0.0) >= 1.2:
            if z_scores.get("acousticness", 0.0) >= 0.4:
                base_label = "Acoustic Instrumental"
            else:
                base_label = "Electronic Instrumental"
        else:
            ranked = sorted(z_scores.items(), key=lambda kv: abs(kv[1]), reverse=True)
            traits: list[str] = []
            for feat, z_val in ranked:
                high_txt, low_txt = _FEATURE_TRAIT_LABELS.get(
                    feat, (f"High {feat}", f"Low {feat}")
                )
                traits.append(high_txt if z_val >= 0 else low_txt)
                if len(traits) == 2:
                    break
            base_label = " & ".join(traits) if traits else f"Cluster {cid}"

        final_label = base_label
        if final_label in used_labels:
            final_label = f"{base_label} (Group {cid})"
        used_labels.add(final_label)
        labels_map[cid] = final_label

    return labels_map


def build_cluster_profiles(
    df_with_clusters: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "is_hit",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate per-cluster audio means, hit rates, top genres, and persona labels."""
    total_rows = len(df_with_clusters)
    global_means = df_with_clusters[feature_cols].mean()
    global_stds = df_with_clusters[feature_cols].std(ddof=0)

    records: list[dict[str, Any]] = []
    for cid, group in df_with_clusters.groupby("cluster"):
        rec: dict[str, Any] = {
            "cluster": int(cid),
            "track_count": int(len(group)),
            "track_share_pct": round((len(group) / total_rows) * 100.0, 2)
            if total_rows > 0
            else 0.0,
        }
        if "popularity" in group.columns:
            rec["mean_popularity"] = round(float(group["popularity"].mean()), 2)
        if target_col in group.columns:
            rec["hit_rate_pct"] = round(float(group[target_col].mean() * 100.0), 2)
        if "track_genre" in group.columns:
            top_g = group["track_genre"].value_counts().head(5).index.tolist()
            rec["top_genres"] = ", ".join(str(g) for g in top_g)

        for col in feature_cols:
            rec[col] = round(float(group[col].mean()), 4)
        records.append(rec)

    profiles_df = pd.DataFrame(records).sort_values("cluster").reset_index(drop=True)
    label_map = assign_cluster_labels(profiles_df, global_means, global_stds, feature_cols)
    profiles_df.insert(1, "cluster_label", profiles_df["cluster"].map(label_map))

    labeled_df = df_with_clusters.copy()
    labeled_df["cluster_label"] = labeled_df["cluster"].map(label_map)
    return labeled_df, profiles_df


def generate_clustering_figures(
    df_with_clusters: pd.DataFrame,
    X_scaled: np.ndarray,
    k_eval: dict[str, Any],
    profiles_df: pd.DataFrame,
    feature_cols: list[str],
    figures_dir: Path,
    dpi: int = 150,
    random_state: int = 42,
) -> list[Path]:
    """Generate and save 3 academic-English clustering diagnostic figures."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    saved_paths: list[Path] = []
    k_records = k_eval["k_evaluations"]
    ks = [rec["k"] for rec in k_records]
    selected_k = k_eval["selected_k"]

    # 1. K-Selection 2x2 diagnostic grid
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    panels = [
        (axes[0, 0], "inertia", "Elbow Method (Inertia)", "Inertia (Lower is Tighter)", "#1d4ed8"),
        (axes[0, 1], "silhouette", "Silhouette Score", "Silhouette (Higher is Better)", "#0f766e"),
        (
            axes[1, 0],
            "calinski_harabasz",
            "Calinski-Harabasz Index",
            "CH Index (Higher is Better)",
            "#7c3aed",
        ),
        (
            axes[1, 1],
            "davies_bouldin",
            "Davies-Bouldin Index",
            "DB Index (Lower is Better)",
            "#dc2626",
        ),
    ]
    for ax, key, title, ylabel, color in panels:
        vals = [rec[key] for rec in k_records]
        ax.plot(ks, vals, marker="o", linewidth=2.0, color=color)
        ax.axvline(
            selected_k,
            color="#d97706",
            linestyle="--",
            linewidth=1.6,
            label=f"Selected K = {selected_k}",
        )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Number of Clusters (K)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(ks)
        ax.legend(loc="best", fontsize=8.5)

    fig.suptitle("K-Means Cluster Count Evaluation (K = 2..10)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    p1 = out_dir / "clustering_k_selection.png"
    fig.savefig(p1, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # 2. PCA 2D scatter plot
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X_scaled)
    var_ratio = pca.explained_variance_ratio_ * 100.0

    n_plot = min(12000, len(df_with_clusters))
    rng = np.random.default_rng(random_state)
    plot_idx = rng.choice(len(df_with_clusters), size=n_plot, replace=False)

    fig, ax = plt.subplots(figsize=(11, 7))
    unique_clusters = sorted(profiles_df["cluster"].tolist())
    cmap = plt.get_cmap("tab10")
    label_lookup = dict(zip(profiles_df["cluster"], profiles_df["cluster_label"]))

    sub_clusters = df_with_clusters["cluster"].to_numpy()[plot_idx]
    sub_coords = coords[plot_idx]

    for idx, cid in enumerate(unique_clusters):
        mask = sub_clusters == cid
        ax.scatter(
            sub_coords[mask, 0],
            sub_coords[mask, 1],
            s=10,
            alpha=0.45,
            color=cmap(idx % 10),
            label=f"C{cid}: {label_lookup[cid]}",
        )

    ax.set_title(f"PCA 2D Projection of K-Means Clusters (K = {selected_k})", fontweight="bold")
    ax.set_xlabel(f"PC1 ({var_ratio[0]:.1f}% Variance)")
    ax.set_ylabel(f"PC2 ({var_ratio[1]:.1f}% Variance)")
    ax.legend(loc="best", markerscale=2.2, fontsize=8.5, frameon=True)
    plt.tight_layout()
    p2 = out_dir / "clustering_pca_2d.png"
    fig.savefig(p2, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Radar Chart + Hit Rate Comparison per Cluster
    fig = plt.figure(figsize=(16, 6.5))
    ax_radar = fig.add_subplot(1, 2, 1, polar=True)
    ax_bar = fig.add_subplot(1, 2, 2)

    centroid_matrix = profiles_df[feature_cols].to_numpy(dtype=float)
    col_min = centroid_matrix.min(axis=0)
    col_max = centroid_matrix.max(axis=0)
    denom = np.where((col_max - col_min) > 1e-12, col_max - col_min, 1.0)
    norm_matrix = (centroid_matrix - col_min) / denom

    angles = np.linspace(0, 2 * np.pi, len(feature_cols), endpoint=False).tolist()
    angles += angles[:1]

    for idx, row in enumerate(profiles_df.itertuples(index=False)):
        values = norm_matrix[idx].tolist()
        values += values[:1]
        color = cmap(idx % 10)
        ax_radar.plot(
            angles,
            values,
            linewidth=2.0,
            color=color,
            label=f"C{row.cluster}: {row.cluster_label}",
        )
        ax_radar.fill(angles, values, color=color, alpha=0.08)

    ax_radar.set_xticks(angles[:-1])
    ax_radar.set_xticklabels([col.replace("_", " ").title() for col in feature_cols], fontsize=8.5)
    ax_radar.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax_radar.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7.5)
    ax_radar.set_title("Normalized Audio Profiles Across Clusters", fontweight="bold", pad=18)
    ax_radar.legend(loc="upper right", bbox_to_anchor=(1.32, 1.12), fontsize=8)

    bar_df = profiles_df.sort_values("hit_rate_pct", ascending=True) if "hit_rate_pct" in profiles_df.columns else profiles_df
    y_labels = [f"C{r.cluster}: {r.cluster_label}" for r in bar_df.itertuples(index=False)]
    if "hit_rate_pct" in bar_df.columns:
        bars = ax_bar.barh(y_labels, bar_df["hit_rate_pct"], color="#0f766e", alpha=0.9)
        for bar, cnt in zip(bars, bar_df["track_count"]):
            ax_bar.text(
                bar.get_width() + 0.3,
                bar.get_y() + bar.get_height() / 2.0,
                f"{bar.get_width():.1f}% ({cnt:,} tracks)",
                va="center",
                fontsize=8.5,
            )
        ax_bar.set_xlim(0, max(float(bar_df["hit_rate_pct"].max()) * 1.35, 10.0))
        ax_bar.set_xlabel("Hit Rate (%)")
        ax_bar.set_title("Hit Rate and Size by Cluster", fontweight="bold")
    else:
        ax_bar.barh(y_labels, bar_df["track_count"], color="#1d4ed8", alpha=0.9)
        ax_bar.set_xlabel("Track Count")
        ax_bar.set_title("Track Count by Cluster", fontweight="bold")

    plt.tight_layout()
    p3 = out_dir / "clustering_radar_charts.png"
    fig.savefig(p3, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    return saved_paths


def save_clustering_metrics(metrics: dict[str, Any], output_path: Path) -> Path:
    """Persist clustering metrics and algorithm comparison to formatted JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)
    return path


def run_clustering_pipeline(
    config: dict[str, Any] | None = None,
    input_csv: Path | None = None,
    generate_plots: bool = True,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Run K-Means evaluation, algorithm comparison, cluster profiling, and artifact export."""
    cfg = config if config is not None else load_config()
    data_cfg = cfg["data"]
    clust_cfg = cfg["clustering"]
    clf_cfg = cfg["classification"]
    proj_cfg = cfg["project"]
    outputs_cfg = cfg["outputs"]
    eda_cfg = cfg.get("eda", {})

    source_path = (
        Path(input_csv)
        if input_csv is not None
        else resolve_path(data_cfg["processed_dir"]) / data_cfg["featured_filename"]
    )
    if not source_path.is_file():
        raise FileNotFoundError(f"Featured dataset CSV not found: {source_path}")

    logger.info("Loading featured dataset for clustering: %s", source_path)
    df = pd.read_csv(source_path)

    feature_cols = list(clust_cfg["features"])
    missing_cols = [col for col in feature_cols if col not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing clustering feature columns: {missing_cols}")

    random_state = int(proj_cfg.get("random_state", 42))
    k_min = int(clust_cfg.get("k_min", 2))
    k_max = int(clust_cfg.get("k_max", 10))
    k_select_min = int(clust_cfg.get("k_select_min", 4))
    k_select_max = int(clust_cfg.get("k_select_max", 6))
    n_init = int(clust_cfg.get("n_init", 10))
    sil_sample = int(clust_cfg.get("silhouette_sample_size", 10000))
    comp_sample = int(clust_cfg.get("comparison_sample_size", 10000))
    target_col = str(clf_cfg.get("target_col", "is_hit"))
    dpi = int(eda_cfg.get("figure_dpi", 150))

    cleaning_cfg = cfg.get("cleaning", {})
    clip_cols = [c for c in cleaning_cfg.get("iqr_clip_columns", ["loudness", "tempo"]) if c in feature_cols]
    iqr_mult = float(cleaning_cfg.get("iqr_multiplier", 1.5))

    clipper = IQRClipper(
        clip_columns=clip_cols,
        multiplier=iqr_mult,
        zero_as_missing_columns=("tempo",),
    )
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(clipper.fit_transform(df[feature_cols]))

    logger.info("Evaluating K-Means across K=%d..%d...", k_min, k_max)
    k_eval = evaluate_kmeans_range(
        X_scaled=X_scaled,
        k_min=k_min,
        k_max=k_max,
        k_select_min=k_select_min,
        k_select_max=k_select_max,
        n_init=n_init,
        silhouette_sample_size=sil_sample,
        random_state=random_state,
    )
    selected_k = k_eval["selected_k"]
    logger.info(
        "Selected K=%d (silhouette=%.4f, DB=%.4f; global silhouette max K=%d at %.4f)",
        selected_k,
        k_eval["selected_k_metrics"]["silhouette"],
        k_eval["selected_k_metrics"]["davies_bouldin"],
        k_eval["global_best_k_by_silhouette"],
        k_eval["global_best_silhouette"],
    )

    cluster_pipe = build_clustering_pipeline(
        n_clusters=selected_k,
        n_init=n_init,
        random_state=random_state,
        clip_columns=clip_cols,
        iqr_multiplier=iqr_mult,
    )
    cluster_labels = cluster_pipe.fit_predict(df[feature_cols])

    clustered_df = df.copy()
    clustered_df["cluster"] = cluster_labels.astype("int64")
    clustered_df, profiles_df = build_cluster_profiles(
        clustered_df, feature_cols=feature_cols, target_col=target_col
    )

    logger.info(
        "Comparing K-Means vs Agglomerative (Ward) vs GMM on %d-row sample...",
        min(comp_sample, len(df)),
    )
    comparison = compare_clustering_algorithms(
        df=df,
        feature_cols=feature_cols,
        n_clusters=selected_k,
        sample_size=comp_sample,
        n_init=n_init,
        random_state=random_state,
        stratify_col=target_col,
    )

    metrics_report: dict[str, Any] = {
        "dataset": {
            "row_count": int(len(df)),
            "clustering_features": feature_cols,
            "feature_count": len(feature_cols),
        },
        "k_selection": k_eval,
        "algorithm_comparison": comparison,
        "cluster_profiles": profiles_df.to_dict(orient="records"),
        "generated_figures": [],
    }

    if generate_plots:
        figures_dir = resolve_path(outputs_cfg["figures_dir"])
        figure_paths = generate_clustering_figures(
            df_with_clusters=clustered_df,
            X_scaled=X_scaled,
            k_eval=k_eval,
            profiles_df=profiles_df,
            feature_cols=feature_cols,
            figures_dir=figures_dir,
            dpi=dpi,
            random_state=random_state,
        )
        metrics_report["generated_figures"] = [path.name for path in figure_paths]
        logger.info("Generated %d clustering figures in %s", len(figure_paths), figures_dir)

    if save_artifacts:
        models_dir = resolve_path(outputs_cfg["models_dir"])
        models_dir.mkdir(parents=True, exist_ok=True)
        model_path = models_dir / clust_cfg.get("model_filename", "cluster_model.joblib")
        joblib.dump(cluster_pipe, model_path)
        logger.info("Saved clustering pipeline model to %s", model_path)

        clustered_path = (
            resolve_path(data_cfg["processed_dir"])
            / data_cfg.get("clustered_filename", "spotify_with_clusters.csv")
        )
        clustered_path.parent.mkdir(parents=True, exist_ok=True)
        clustered_df.to_csv(clustered_path, index=False)
        logger.info("Saved clustered dataset to %s", clustered_path)

        reports_dir = resolve_path(outputs_cfg["reports_dir"])
        reports_dir.mkdir(parents=True, exist_ok=True)
        profiles_path = reports_dir / clust_cfg.get("profiles_filename", "cluster_profiles.csv")
        profiles_df.to_csv(profiles_path, index=False)
        logger.info("Saved cluster profiles to %s", profiles_path)

        metrics_path = reports_dir / clust_cfg.get(
            "metrics_report_filename", "clustering_metrics.json"
        )
        save_clustering_metrics(metrics_report, metrics_path)
        logger.info("Saved clustering metrics report to %s", metrics_path)

    return metrics_report


def main() -> None:
    """CLI entrypoint for clustering analysis."""
    parser = argparse.ArgumentParser(
        description="Run K-Means clustering, algorithm comparison, and cluster profiling."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Optional path to featured CSV (defaults to config data.processed_dir/featured_filename).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PNG clustering figures.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Skip saving model, clustered CSV, profiles CSV, and metrics JSON.",
    )
    args = parser.parse_args()

    run_clustering_pipeline(
        input_csv=args.input_csv,
        generate_plots=not args.no_plots,
        save_artifacts=not args.no_save,
    )


if __name__ == "__main__":
    main()
