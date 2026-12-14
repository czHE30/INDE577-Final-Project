"""Build the project's data files from an OpenRouter panel release.

The source is a folder of panels built from the OpenRouter Data API and public
model catalog (release 2026-11-23, folder ``panels_2026-11-24``). This script
copies a documented subset of columns verbatim -- no values are changed -- so
that every notebook can be reproduced from a fresh clone without the full
release, and records SHA-256 hashes of every input and output.

Usage::

    uv run python scripts/build_openrouter_dataset.py --source PATH/TO/panels_2026-11-24

Outputs (in ``data/``):

* ``openrouter_models.csv`` -- one row per catalog model (cross-section).
* ``openrouter_market_day.csv`` -- one row per day, market-wide aggregates.
* ``source_inventory.csv`` -- every table in the source release with its unit,
  primary key, time span, and size, used by notebook 00 to explain the data set.
* ``manifest.json`` -- hashes and row counts for provenance.

Data license: OpenRouter Data API data are CC BY 4.0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

MODEL_COLUMNS = [
    # identity
    "id", "canonical_slug", "name", "author", "is_free_variant", "is_alias",
    "open_weights", "created_utc", "snapshot",
    # technical attributes
    "context_length", "top_provider_max_completion_tokens", "modality",
    "input_modalities", "output_modalities", "in_default_list",
    "n_supported_parameters", "supports_reasoning", "supports_tools",
    "supports_structured_outputs", "supports_response_format",
    "supports_web_search_options",
    # prices (USD per million tokens)
    "price_prompt_per_mtok", "price_completion_per_mtok",
    # supply side: who serves the model and how well
    "n_endpoints", "n_providers", "n_quantizations", "ep_uptime_1d_median",
    "ep_latency_30m_p50_median", "ep_throughput_30m_p50_median",
    # benchmark scores (Artificial Analysis indices, OpenRouter GPQA run)
    "aa_intelligence_index", "aa_finance_and_accounting_index",
    "aa_strategy_and_ops_index", "aa_legal_index",
    "aa_healthcare_and_medical_index", "aa_engineering_index",
    "aa_economics_index", "aa_cyber_index", "aa_openness_index",
    "aa_multilingual_index", "aa_decision_index", "or_gpqa_diamond_score",
    # demand side: usage in the daily top-50 ranking (2025-01-01 to 2026-11-22)
    "usage_tokens_top50_total", "usage_days_top50", "usage_first_date_top50",
    "usage_last_date_top50",
]  # fmt: skip

# Unit, primary key and time span of each table, from the release's
# README_panels.md ("overview" and "how to join" sections).
INVENTORY = [
    ("model_attributes", "catalog model (cross-section)", "id", "snapshot 2026-11-23"),
    ("panel_model_day", "model x day (days in the top 50)", "model_permaslug, date",
     "2025-01-01 to 2026-11-22"),
    ("panel_model_day_balanced", "model x day (every day after first top-50 entry)",
     "model_permaslug, date", "2025-01-01 to 2026-11-22"),
    ("panel_author_day", "developer x day", "author, date", "2025-01-01 to 2026-11-22"),
    ("market_day", "day", "date", "2025-01-01 to 2026-11-22"),
    ("ranking_slug_matches", "ranking model id -> catalog id", "model_permaslug", "-"),
    ("app_attributes", "app (cross-section)", "app_id", "-"),
    ("panel_app_day", "app x day", "app_id, window_start", "2025-01-01 to 2025-03-26"),
    ("panel_app_week", "app x week", "app_id, window_start",
     "2025-01-01 to 2026-11-16"),
    ("panel_app_month", "app x month", "app_id, window_start",
     "2025-01-01 to 2026-11-01"),
    ("model_attributes_daily", "catalog model x snapshot day", "id, snapshot_date",
     "2026-11-23 to 2026-11-24"),
    ("endpoints_combined_daily", "endpoint x snapshot day",
     "catalog_model_id, tag, snapshot_date", "2026-11-23 to 2026-11-24"),
    ("benchmarks_unique_daily", "benchmark record x snapshot day",
     "source, model_permaslug, arena, category, benchmark_type, snapshot_date",
     "2026-11-23 to 2026-11-24"),
    ("design_arena_daily", "model x Design Arena record x snapshot day",
     "catalog_model_id, arena, category, snapshot_date", "2026-11-23 to 2026-11-24"),
]  # fmt: skip


#: Unix line endings on every platform, so the output bytes (and their SHA-256
#: hashes in manifest.json) do not depend on the operating system.
CSV_OPTIONS = {"index": False, "lineterminator": "\n"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="folder that contains model_attributes.csv etc.",
    )
    args = parser.parse_args()
    src: Path = args.source
    DATA.mkdir(exist_ok=True)
    manifest: dict = {"source_folder_name": src.name, "inputs": {}, "outputs": {}}

    models = pd.read_csv(src / "model_attributes.csv", low_memory=False)
    missing = [c for c in MODEL_COLUMNS if c not in models.columns]
    if missing:
        raise SystemExit(f"Source is missing expected columns: {missing}")
    if models["id"].duplicated().any():
        raise SystemExit("model_attributes.id is not unique; refusing to continue.")
    models[MODEL_COLUMNS].to_csv(DATA / "openrouter_models.csv", **CSV_OPTIONS)

    market = pd.read_csv(src / "market_day.csv")
    if market["date"].duplicated().any():
        raise SystemExit("market_day.date is not unique; refusing to continue.")
    market.to_csv(DATA / "openrouter_market_day.csv", **CSV_OPTIONS)

    rows = []
    for table, unit, key, span in INVENTORY:
        path = src / f"{table}.csv"
        if not path.exists():
            raise SystemExit(f"Missing source table: {path.name}")
        frame = pd.read_csv(path, low_memory=False)
        rows.append(
            {
                "table": table,
                "unit": unit,
                "primary_key": key,
                "time_span": span,
                "n_rows": len(frame),
                "n_columns": frame.shape[1],
            }
        )
        manifest["inputs"][path.name] = {"sha256": sha256(path), "rows": len(frame)}
    pd.DataFrame(rows).to_csv(DATA / "source_inventory.csv", **CSV_OPTIONS)

    for name in (
        "openrouter_models.csv",
        "openrouter_market_day.csv",
        "source_inventory.csv",
    ):
        out = DATA / name
        manifest["outputs"][name] = {
            "sha256": sha256(out),
            "rows": len(pd.read_csv(out)),
        }
    (DATA / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(manifest["outputs"], indent=2))


if __name__ == "__main__":
    main()
