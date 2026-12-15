"""Tests for the OpenRouter data helpers, using the committed data extract."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from ml577.datasets import (
    FEATURE_DESCRIPTIONS,
    find_data_dir,
    load_openrouter_market_day,
    load_openrouter_models,
    text_llm_table,
)


@pytest.fixture(scope="module")
def models():
    return load_openrouter_models()


def test_models_extract_has_unique_key_and_expected_size(models):
    assert len(models) == 743
    assert models["id"].is_unique


def test_market_day_has_one_row_per_day():
    market = load_openrouter_market_day()
    assert market["date"].is_unique
    assert len(market) == 689
    assert (market["share_open_weights"].dropna().between(0, 1)).all()


def test_text_table_filters_and_features(models):
    table = text_llm_table(models)
    assert table.index.is_unique
    assert set(FEATURE_DESCRIPTIONS) <= set(table.columns)
    numeric = table[list(FEATURE_DESCRIPTIONS)]
    assert not numeric.isna().any().any()
    assert (table["log10_price_completion"] > -np.inf).all()
    flags = [c for c in table if c.startswith(("supports_", "accepts_"))]
    assert set(np.unique(table[flags].to_numpy())) <= {0, 1}
    # Filtering rules: no free variants, no aliases, text output only.
    kept = models.set_index("id").loc[table.index]
    assert (kept["is_free_variant"] == 0).all() and (kept["is_alias"] == 0).all()
    assert not table.index.str.endswith(":batch").any()
    assert (kept["output_modalities"] == '["text"]').all()


def test_text_table_is_row_wise(models):
    # Building the table on a subset gives the same rows as on the full data,
    # i.e. no statistic is shared across rows (no leakage through features).
    full = text_llm_table(models)
    half = text_llm_table(models.iloc[::2])
    pd.testing.assert_frame_equal(half, full.loc[half.index])


def test_find_data_dir_error_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_openrouter_dataset"):
        find_data_dir(tmp_path)


def test_find_data_dir_works_outside_the_repository(tmp_path, monkeypatch):
    # Started from an unrelated folder, the loader falls back to the folders
    # above the package source, so the data is still found.
    expected = find_data_dir()
    monkeypatch.chdir(tmp_path)
    assert find_data_dir() == expected


def test_data_files_match_the_manifest_hashes():
    """The committed files are exactly the ones the build script produced."""
    data = find_data_dir()
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    for name, info in manifest["outputs"].items():
        digest = hashlib.sha256((data / name).read_bytes()).hexdigest()
        assert digest == info["sha256"], f"{name} differs from manifest.json"
