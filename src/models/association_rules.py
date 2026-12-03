"""Association rules mining (FP-Growth) for audio features, clusters, and Hit patterns."""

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
from mlxtend.frequent_patterns import association_rules, fpgrowth

from src.config import load_config, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)

_EMPTY_RULES_COLS = [
    "antecedents",
    "consequents",
    "support",
    "confidence",
    "lift",
    "leverage",
    "conviction",
    "rule_length",
]

_MACRO_GENRE_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("Pop", ("pop", "k-pop", "j-pop", "cantopop", "mandopop", "indie-pop", "power-pop", "synth-pop", "dance")),
    ("Rock_Metal", ("rock", "metal", "punk", "grunge", "emo", "goth", "hardcore", "grindcore", "alt-rock", "guitar")),
    ("Electronic_Dance", ("edm", "electro", "house", "techno", "trance", "dubstep", "drum-and-bass", "breakbeat", "club", "disco", "garage", "idm", "minimal", "detroit")),
    ("HipHop_RnB", ("hip-hop", "r-n-b", "rap", "trap", "trip-hop", "funk", "groove")),
    ("Acoustic_Folk", ("acoustic", "folk", "country", "bluegrass", "singer-songwriter", "songwriter", "honky-tonk", "indie")),
    ("Latin_World", ("latin", "latino", "salsa", "samba", "reggaeton", "reggae", "forro", "mpb", "pagode", "sertanejo", "brazil", "afrobeat", "indian", "iranian", "turkish", "french", "german", "spanish", "swedish", "malay", "tango", "world", "dancehall", "dub", "ska")),
    ("Classical_Ambient", ("classical", "ambient", "piano", "opera", "new-age", "sleep", "study", "chill", "soundtrack", "anime")),
    ("Jazz_Blues_Soul", ("jazz", "blues", "soul", "gospel")),
]


def map_macro_genre(genre: Any) -> str:
    """Group fine-grained Spotify track_genre values into 9 interpretable macro-genre families."""
    g = str(genre).strip().lower() if pd.notna(genre) else ""
    if not g:
        return "Other"
    for family, keywords in _MACRO_GENRE_KEYWORDS:
        if g in keywords or any(kw in g for kw in keywords):
            return family
    return "Other"


def discretize_audio_features(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Discretize audio features with hybrid quantile/domain bins and format context items."""
    ar_cfg = config.get("association_rules", {})
    clf_cfg = config.get("classification", {})
    target_col = str(clf_cfg.get("target_col", "is_hit"))

    quantile_features = list(ar_cfg.get("quantile_features", []))
    domain_bins = dict(ar_cfg.get("domain_bins", {}))

    discretized = pd.DataFrame(index=df.index)
    bin_metadata: dict[str, Any] = {"quantile_bins": {}, "domain_bins": {}}

    for col in quantile_features:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        binned, edges = pd.qcut(series, q=3, retbins=True, duplicates="drop")
        n_bins = len(edges) - 1
        labels = ["Low", "Medium", "High"][:n_bins] if n_bins <= 3 else [f"Q{i+1}" for i in range(n_bins)]
        discretized[col] = pd.qcut(series, q=3, labels=labels, duplicates="drop").astype(str)
        bin_metadata["quantile_bins"][col] = {
            "edges": [round(float(e), 4) for e in edges],
            "labels": labels,
        }

    for col, spec in domain_bins.items():
        if col not in df.columns:
            continue
        bins = [float(b) for b in spec["bins"]]
        labels = [str(lb) for lb in spec["labels"]]
        series = pd.to_numeric(df[col], errors="coerce")
        # Clamp strictly to [bins[0], bins[-1]] so edge values do not produce NaN
        clamped = series.clip(lower=bins[0], upper=bins[-1])
        discretized[col] = pd.cut(
            clamped, bins=bins, labels=labels, include_lowest=True
        ).astype(str)
        bin_metadata["domain_bins"][col] = {"bins": bins, "labels": labels}

    if "cluster" in df.columns:
        if "cluster_label" in df.columns:
            discretized["cluster"] = (
                "C"
                + df["cluster"].astype(int).astype(str)
                + "_"
                + df["cluster_label"].astype(str)
            )
        else:
            discretized["cluster"] = "C" + df["cluster"].astype(int).astype(str)

    if "explicit" in df.columns:
        discretized["explicit"] = np.where(df["explicit"].astype(int) == 1, "Yes", "No")

    if "is_collab" in df.columns:
        discretized["is_collab"] = np.where(df["is_collab"].astype(int) == 1, "Yes", "No")

    if bool(ar_cfg.get("include_macro_genre", True)) and "track_genre" in df.columns:
        discretized["macro_genre"] = df["track_genre"].map(map_macro_genre)

    if target_col in df.columns:
        discretized["is_hit"] = np.where(df[target_col].astype(int) == 1, "Hit", "NotHit")

    return discretized, bin_metadata


def encode_transactions(
    discretized_df: pd.DataFrame,
    include_cols: list[str] | None = None,
    drop_items: list[str] | None = None,
) -> pd.DataFrame:
    """Convert discretized categorical columns into a boolean FP-Growth transaction matrix."""
    cols = (
        [c for c in include_cols if c in discretized_df.columns]
        if include_cols is not None
        else list(discretized_df.columns)
    )
    tx_df = pd.get_dummies(discretized_df[cols], prefix_sep="=", dtype=bool)
    if drop_items:
        to_drop = [item for item in drop_items if item in tx_df.columns]
        if to_drop:
            tx_df = tx_df.drop(columns=to_drop)
    return tx_df


def mine_rules_fpgrowth(
    tx_df: pd.DataFrame,
    min_support: float = 0.05,
    min_confidence: float = 0.4,
    min_lift: float = 1.2,
    max_len: int = 4,
    single_consequent_only: bool = True,
    required_consequent: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run FP-Growth frequent itemset mining and extract filtered association rules."""
    if tx_df.empty:
        return pd.DataFrame(columns=["itemsets", "support", "length"]), pd.DataFrame(
            columns=_EMPTY_RULES_COLS
        )

    itemsets = fpgrowth(
        tx_df.astype(bool),
        min_support=min_support,
        use_colnames=True,
        max_len=max_len,
    )

    if itemsets.empty:
        return pd.DataFrame(columns=["itemsets", "support", "length"]), pd.DataFrame(
            columns=_EMPTY_RULES_COLS
        )

    itemsets["length"] = itemsets["itemsets"].apply(len)
    itemsets_out = itemsets.copy()
    itemsets_out["itemsets"] = itemsets_out["itemsets"].apply(
        lambda s: " AND ".join(sorted(str(x) for x in s))
    )
    itemsets_out["support"] = itemsets_out["support"].round(6)
    itemsets_out = itemsets_out.sort_values(
        by=["support", "length"], ascending=[False, True]
    ).reset_index(drop=True)

    # Require at least one multi-item frequent itemset before calling association_rules
    if int((itemsets["length"] >= 2).sum()) == 0:
        return itemsets_out, pd.DataFrame(columns=_EMPTY_RULES_COLS)

    raw_rules = association_rules(
        itemsets, metric="confidence", min_threshold=min_confidence
    )
    if raw_rules.empty:
        return itemsets_out, pd.DataFrame(columns=_EMPTY_RULES_COLS)

    filtered = raw_rules.loc[raw_rules["lift"] >= min_lift].copy()
    if single_consequent_only and not filtered.empty:
        filtered = filtered.loc[filtered["consequents"].apply(len) == 1].copy()

    if required_consequent is not None and not filtered.empty:
        filtered = filtered.loc[
            filtered["consequents"].apply(lambda s: required_consequent in s)
        ].copy()

    if filtered.empty:
        return itemsets_out, pd.DataFrame(columns=_EMPTY_RULES_COLS)

    filtered["rule_length"] = filtered["antecedents"].apply(len) + filtered[
        "consequents"
    ].apply(len)
    filtered["antecedents"] = filtered["antecedents"].apply(
        lambda s: " AND ".join(sorted(str(x) for x in s))
    )
    filtered["consequents"] = filtered["consequents"].apply(
        lambda s: " AND ".join(sorted(str(x) for x in s))
    )

    # Replace infinite conviction with None/NaN-safe large float or null in JSON
    filtered["conviction"] = filtered["conviction"].replace([np.inf, -np.inf], np.nan)

    rules_out = (
        filtered[_EMPTY_RULES_COLS]
        .sort_values(by=["lift", "confidence", "support"], ascending=[False, False, False])
        .reset_index(drop=True)
    )
    for col in ("support", "confidence", "lift", "leverage", "conviction"):
        rules_out[col] = rules_out[col].round(4)

    return itemsets_out, rules_out


def generate_association_figures(
    general_rules: pd.DataFrame,
    hit_rules: pd.DataFrame,
    figures_dir: Path,
    dpi: int = 150,
) -> list[Path]:
    """Generate and save academic-English scatter and top-rules charts."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    saved_paths: list[Path] = []

    # 1. General Rules: Support vs Confidence (colored by Lift) + Top 12 by Lift
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    if not general_rules.empty:
        sc = axes[0].scatter(
            general_rules["support"],
            general_rules["confidence"],
            c=general_rules["lift"],
            cmap="viridis",
            s=45,
            alpha=0.75,
            edgecolors="black",
            linewidths=0.3,
        )
        cbar = plt.colorbar(sc, ax=axes[0])
        cbar.set_label("Lift")
        axes[0].set_title("General Association Rules: Support vs Confidence", fontweight="bold")
        axes[0].set_xlabel("Support")
        axes[0].set_ylabel("Confidence")

        top_gen = general_rules.head(12).iloc[::-1]
        labels = [
            f"{r.antecedents} => {r.consequents}" for r in top_gen.itertuples(index=False)
        ]
        bars = axes[1].barh(labels, top_gen["lift"], color="#1d4ed8", alpha=0.9)
        for bar, conf in zip(bars, top_gen["confidence"]):
            axes[1].text(
                bar.get_width() + 0.03,
                bar.get_y() + bar.get_height() / 2.0,
                f"Lift {bar.get_width():.2f} (Conf {conf*100:.1f}%)",
                va="center",
                fontsize=7.5,
            )
        axes[1].set_xlim(0, max(float(top_gen["lift"].max()) * 1.35, 2.0))
        axes[1].set_title("Top 12 General Rules by Lift", fontweight="bold")
        axes[1].set_xlabel("Lift")
        axes[1].tick_params(axis="y", labelsize=8)
    else:
        axes[0].text(0.5, 0.5, "No general rules found", ha="center", va="center")
        axes[1].set_visible(False)

    plt.tight_layout()
    p1 = out_dir / "association_rules_scatter.png"
    fig.savefig(p1, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Hit-Targeted Rules (Antecedent => is_hit=Hit)
    fig, ax = plt.subplots(figsize=(12, 6.5))
    if not hit_rules.empty:
        top_hit = hit_rules.head(15).iloc[::-1]
        bars = ax.barh(top_hit["antecedents"], top_hit["lift"], color="#0f766e", alpha=0.9)
        ax.axvline(1.0, color="#94a3b8", linestyle="--", linewidth=1.2, label="Baseline Lift = 1.0")
        for bar, conf, supp in zip(bars, top_hit["confidence"], top_hit["support"]):
            ax.text(
                bar.get_width() + 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"Lift {bar.get_width():.2f} | Hit Rate {conf*100:.1f}% | Supp {supp*100:.1f}%",
                va="center",
                fontsize=8,
            )
        ax.set_xlim(0, max(float(top_hit["lift"].max()) * 1.45, 2.0))
        ax.set_title("Top 15 Association Rules Pointing to is_hit=Hit", fontweight="bold")
        ax.set_xlabel("Lift over Baseline Hit Rate")
        ax.set_ylabel("Rule Antecedent")
        ax.tick_params(axis="y", labelsize=8.5)
        ax.legend(loc="lower right")
    else:
        ax.text(
            0.5,
            0.5,
            "No Hit-targeted rules met configured thresholds",
            ha="center",
            va="center",
        )
        ax.set_title("Hit-Targeted Association Rules", fontweight="bold")

    plt.tight_layout()
    p2 = out_dir / "association_hit_rules.png"
    fig.savefig(p2, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    return saved_paths


def _rules_df_to_records(df: pd.DataFrame, limit: int = 30) -> list[dict[str, Any]]:
    """Convert top rows of a rules DataFrame to JSON-safe dicts (replacing NaN with None)."""
    if df.empty:
        return []
    sub = df.head(limit).copy()
    records = sub.to_dict(orient="records")
    clean_records: list[dict[str, Any]] = []
    for rec in records:
        clean_records.append(
            {
                str(k): (None if (isinstance(v, float) and np.isnan(v)) else v)
                for k, v in rec.items()
            }
        )
    return clean_records


def save_association_summary(summary: dict[str, Any], output_path: Path) -> Path:
    """Persist association rules summary dictionary to a formatted JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
    return path


def run_association_rules_pipeline(
    config: dict[str, Any] | None = None,
    input_csv: Path | None = None,
    generate_plots: bool = True,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Discretize audio features and mine both general and Hit-targeted FP-Growth rules."""
    cfg = config if config is not None else load_config()
    data_cfg = cfg["data"]
    ar_cfg = cfg["association_rules"]
    outputs_cfg = cfg["outputs"]
    eda_cfg = cfg.get("eda", {})

    source_path = (
        Path(input_csv)
        if input_csv is not None
        else resolve_path(data_cfg["processed_dir"]) / data_cfg["clustered_filename"]
    )
    if not source_path.is_file():
        raise FileNotFoundError(f"Clustered dataset CSV not found: {source_path}")

    logger.info("Loading clustered dataset for association rules: %s", source_path)
    df = pd.read_csv(source_path)

    discretized_df, bin_metadata = discretize_audio_features(df, cfg)

    general_cols = [col for col in discretized_df.columns if col != "is_hit"]
    tx_general = encode_transactions(discretized_df, include_cols=general_cols)

    min_support = float(ar_cfg.get("min_support", 0.05))
    min_confidence = float(ar_cfg.get("min_confidence", 0.4))
    min_lift = float(ar_cfg.get("min_lift", 1.2))
    max_len = int(ar_cfg.get("max_len", 4))
    single_consequent_only = bool(ar_cfg.get("single_consequent_only", True))
    dpi = int(eda_cfg.get("figure_dpi", 150))

    logger.info(
        "Mining general FP-Growth rules (min_support=%.3f, min_conf=%.2f, min_lift=%.2f, max_len=%d)...",
        min_support,
        min_confidence,
        min_lift,
        max_len,
    )
    general_itemsets, general_rules = mine_rules_fpgrowth(
        tx_general,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
        max_len=max_len,
        single_consequent_only=single_consequent_only,
        required_consequent=None,
    )

    # Branch 2: Hit-targeted rules (drop is_hit=NotHit so FP-Growth focuses only on Hit patterns)
    hit_cfg = ar_cfg.get("hit_rules", {})
    hit_min_support = float(hit_cfg.get("min_support", 0.015))
    hit_min_confidence = float(hit_cfg.get("min_confidence", 0.15))
    hit_min_lift = float(hit_cfg.get("min_lift", 1.3))
    hit_max_len = int(hit_cfg.get("max_len", 4))

    tx_hit = encode_transactions(
        discretized_df,
        include_cols=list(discretized_df.columns),
        drop_items=["is_hit=NotHit"],
    )
    logger.info(
        "Mining Hit-targeted FP-Growth rules (min_support=%.3f, min_conf=%.2f, min_lift=%.2f, max_len=%d)...",
        hit_min_support,
        hit_min_confidence,
        hit_min_lift,
        hit_max_len,
    )
    hit_itemsets, hit_rules = mine_rules_fpgrowth(
        tx_hit,
        min_support=hit_min_support,
        min_confidence=hit_min_confidence,
        min_lift=hit_min_lift,
        max_len=hit_max_len,
        single_consequent_only=True,
        required_consequent="is_hit=Hit",
    )

    summary: dict[str, Any] = {
        "dataset": {
            "transaction_count": int(len(df)),
            "general_item_count": int(tx_general.shape[1]),
            "hit_branch_item_count": int(tx_hit.shape[1]),
            "baseline_hit_rate_pct": round(float(tx_hit["is_hit=Hit"].mean() * 100.0), 2)
            if "is_hit=Hit" in tx_hit.columns
            else 0.0,
        },
        "discretization": bin_metadata,
        "general_rules_summary": {
            "min_support": min_support,
            "min_confidence": min_confidence,
            "min_lift": min_lift,
            "max_len": max_len,
            "single_consequent_only": single_consequent_only,
            "frequent_itemset_count": int(len(general_itemsets)),
            "rule_count": int(len(general_rules)),
            "max_lift": round(float(general_rules["lift"].max()), 4)
            if not general_rules.empty
            else None,
            "top_rules": _rules_df_to_records(general_rules, limit=30),
        },
        "hit_rules_summary": {
            "min_support": hit_min_support,
            "min_confidence": hit_min_confidence,
            "min_lift": hit_min_lift,
            "max_len": hit_max_len,
            "frequent_itemset_count": int(len(hit_itemsets)),
            "rule_count": int(len(hit_rules)),
            "max_lift": round(float(hit_rules["lift"].max()), 4)
            if not hit_rules.empty
            else None,
            "top_rules": _rules_df_to_records(hit_rules, limit=30),
        },
        "generated_figures": [],
    }

    if generate_plots:
        figures_dir = resolve_path(outputs_cfg["figures_dir"])
        figure_paths = generate_association_figures(
            general_rules=general_rules,
            hit_rules=hit_rules,
            figures_dir=figures_dir,
            dpi=dpi,
        )
        summary["generated_figures"] = [path.name for path in figure_paths]
        logger.info("Generated %d association rules figures in %s", len(figure_paths), figures_dir)

    if save_artifacts:
        reports_dir = resolve_path(outputs_cfg["reports_dir"])
        reports_dir.mkdir(parents=True, exist_ok=True)

        itemsets_path = reports_dir / ar_cfg.get("itemsets_filename", "frequent_itemsets.csv")
        rules_path = reports_dir / ar_cfg.get("rules_filename", "association_rules.csv")
        hit_rules_path = reports_dir / ar_cfg.get("hit_rules_filename", "hit_association_rules.csv")
        summary_path = reports_dir / ar_cfg.get(
            "summary_filename", "association_rules_summary.json"
        )

        general_itemsets.to_csv(itemsets_path, index=False)
        general_rules.to_csv(rules_path, index=False)
        hit_rules.to_csv(hit_rules_path, index=False)
        save_association_summary(summary, summary_path)

        logger.info(
            "Saved itemsets (%d), general rules (%d), hit rules (%d), and summary JSON.",
            len(general_itemsets),
            len(general_rules),
            len(hit_rules),
        )

    return summary


def main() -> None:
    """CLI entrypoint for FP-Growth association rules mining."""
    parser = argparse.ArgumentParser(
        description="Mine general and Hit-targeted association rules via FP-Growth."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Optional path to clustered CSV (defaults to config data.processed_dir/clustered_filename).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PNG visualization figures.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Skip saving CSV tables and JSON summary.",
    )
    args = parser.parse_args()

    run_association_rules_pipeline(
        input_csv=args.input_csv,
        generate_plots=not args.no_plots,
        save_artifacts=not args.no_save,
    )


if __name__ == "__main__":
    main()
