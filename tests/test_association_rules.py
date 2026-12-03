"""Tests for Task 8 FP-Growth association rules mining."""

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config
from src.models.association_rules import (
    discretize_audio_features,
    encode_transactions,
    map_macro_genre,
    mine_rules_fpgrowth,
    run_association_rules_pipeline,
)


def _make_sample_clustered_df(n_rows: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows: list[dict[str, Any]] = []
    for i in range(n_rows):
        group = i % 3
        if group == 0:
            # High-energy danceable cluster, elevated Hit rate
            rows.append(
                {
                    "track_id": f"t{i}",
                    "danceability": float(rng.uniform(0.72, 0.92)),
                    "energy": float(rng.uniform(0.75, 0.95)),
                    "loudness": float(rng.uniform(-5.5, -2.5)),
                    "speechiness": float(rng.uniform(0.04, 0.08)),
                    "acousticness": float(rng.uniform(0.01, 0.12)),
                    "instrumentalness": 0.0,
                    "liveness": float(rng.uniform(0.08, 0.16)),
                    "valence": float(rng.uniform(0.68, 0.92)),
                    "tempo": float(rng.uniform(120.0, 140.0)),
                    "cluster": 1,
                    "cluster_label": "Upbeat & Danceable",
                    "explicit": 1 if i % 2 == 0 else 0,
                    "is_collab": 1 if i % 2 == 0 else 0,
                    "is_hit": 1 if i % 2 == 0 else 0,
                }
            )
        elif group == 1:
            # Acoustic instrumental cluster, low Hit rate
            rows.append(
                {
                    "track_id": f"t{i}",
                    "danceability": float(rng.uniform(0.25, 0.45)),
                    "energy": float(rng.uniform(0.15, 0.35)),
                    "loudness": float(rng.uniform(-16.0, -11.0)),
                    "speechiness": float(rng.uniform(0.03, 0.05)),
                    "acousticness": float(rng.uniform(0.75, 0.95)),
                    "instrumentalness": float(rng.uniform(0.7, 0.95)),
                    "liveness": float(rng.uniform(0.08, 0.15)),
                    "valence": float(rng.uniform(0.12, 0.32)),
                    "tempo": float(rng.uniform(75.0, 98.0)),
                    "cluster": 4,
                    "cluster_label": "Acoustic Instrumental",
                    "explicit": 0,
                    "is_collab": 0,
                    "is_hit": 0,
                }
            )
        else:
            # Mid-range studio tracks
            rows.append(
                {
                    "track_id": f"t{i}",
                    "danceability": float(rng.uniform(0.50, 0.65)),
                    "energy": float(rng.uniform(0.48, 0.68)),
                    "loudness": float(rng.uniform(-9.5, -6.5)),
                    "speechiness": float(rng.uniform(0.16, 0.35)),
                    "acousticness": float(rng.uniform(0.25, 0.50)),
                    "instrumentalness": float(rng.uniform(0.10, 0.30)),
                    "liveness": float(rng.uniform(0.55, 0.85)),
                    "valence": float(rng.uniform(0.40, 0.60)),
                    "tempo": float(rng.uniform(102.0, 118.0)),
                    "cluster": 2,
                    "cluster_label": "Acoustic & Low-Energy",
                    "explicit": 0,
                    "is_collab": 0,
                    "is_hit": 1 if i % 9 == 0 else 0,
                }
            )
    return pd.DataFrame(rows)


def _make_temp_config(tmp_path: Path) -> dict[str, Any]:
    cfg = copy.deepcopy(load_config())
    cfg["data"]["processed_dir"] = str(tmp_path / "processed")
    cfg["outputs"]["reports_dir"] = str(tmp_path / "reports")
    cfg["outputs"]["figures_dir"] = str(tmp_path / "figures")
    cfg["eda"]["figure_dpi"] = 80
    return cfg


def test_discretize_audio_features_applies_hybrid_quantile_and_domain_bins() -> None:
    cfg = load_config()
    df = _make_sample_clustered_df(90)
    disc, meta = discretize_audio_features(df, cfg)

    assert set(disc["energy"].unique()) == {"Low", "Medium", "High"}
    assert set(disc["instrumentalness"].unique()) == {"Vocal", "Mixed", "Instrumental"}
    assert set(disc["speechiness"].unique()) == {"Low", "Medium", "High"}
    assert set(disc["liveness"].unique()) == {"Studio", "Live"}
    assert set(disc["is_hit"].unique()) == {"Hit", "NotHit"}
    assert "energy" in meta["quantile_bins"]
    assert "instrumentalness" in meta["domain_bins"]


def test_map_macro_genre_and_discretization_includes_macro_genre() -> None:
    assert map_macro_genre("pop") == "Pop"
    assert map_macro_genre("k-pop") == "Pop"
    assert map_macro_genre("black-metal") == "Rock_Metal"
    assert map_macro_genre("edm") == "Electronic_Dance"
    assert map_macro_genre("classical") == "Classical_Ambient"
    assert map_macro_genre("unknown-xyz") == "Other"

    cfg = load_config()
    df = _make_sample_clustered_df(30)
    df["track_genre"] = ["pop", "classical", "rock"] * 10
    disc, _ = discretize_audio_features(df, cfg)
    assert "macro_genre" in disc.columns
    assert set(disc["macro_genre"].unique()) == {"Pop", "Classical_Ambient", "Rock_Metal"}


def test_encode_transactions_and_mine_rules_filters_single_consequent_and_lift() -> None:
    cfg = load_config()
    df = _make_sample_clustered_df(120)
    disc, _ = discretize_audio_features(df, cfg)
    tx = encode_transactions(disc, include_cols=["danceability", "energy", "loudness", "is_hit"], drop_items=["is_hit=NotHit"])

    assert "is_hit=NotHit" not in tx.columns
    assert "is_hit=Hit" in tx.columns
    assert all(dtype == bool for dtype in tx.dtypes)

    itemsets, hit_rules = mine_rules_fpgrowth(
        tx,
        min_support=0.05,
        min_confidence=0.25,
        min_lift=1.3,
        max_len=3,
        single_consequent_only=True,
        required_consequent="is_hit=Hit",
    )

    assert not itemsets.empty
    assert not hit_rules.empty
    assert set(hit_rules["consequents"]) == {"is_hit=Hit"}
    assert (hit_rules["lift"] >= 1.3).all()


def test_run_association_rules_pipeline_end_to_end_saves_reports_and_figures(
    tmp_path: Path,
) -> None:
    cfg = _make_temp_config(tmp_path)
    proc_dir = Path(cfg["data"]["processed_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    clustered_csv = proc_dir / cfg["data"]["clustered_filename"]
    _make_sample_clustered_df(180).to_csv(clustered_csv, index=False)

    summary = run_association_rules_pipeline(
        config=cfg, generate_plots=True, save_artifacts=True
    )

    assert summary["general_rules_summary"]["rule_count"] > 0
    assert summary["hit_rules_summary"]["rule_count"] > 0
    assert len(summary["generated_figures"]) == 2

    reports_dir = Path(cfg["outputs"]["reports_dir"])
    assert (reports_dir / cfg["association_rules"]["itemsets_filename"]).is_file()
    assert (reports_dir / cfg["association_rules"]["rules_filename"]).is_file()
    assert (reports_dir / cfg["association_rules"]["hit_rules_filename"]).is_file()

    summary_path = reports_dir / cfg["association_rules"]["summary_filename"]
    assert summary_path.is_file()
    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded["dataset"]["transaction_count"] == 180

    figures_dir = Path(cfg["outputs"]["figures_dir"])
    for fig_name in summary["generated_figures"]:
        fig_path = figures_dir / fig_name
        assert fig_path.is_file()
        assert fig_path.stat().st_size > 0
