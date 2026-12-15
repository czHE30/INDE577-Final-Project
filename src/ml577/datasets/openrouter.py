"""Loading and feature construction for the OpenRouter model catalog extract.

The extract lives in the repository's ``data/`` folder and is produced by
``scripts/build_openrouter_dataset.py`` from an OpenRouter panel release
(Data API data, CC BY 4.0). These helpers are pure pandas/NumPy
transformations; they never use information from a test split, so they can be
applied before splitting without leaking test-set statistics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "find_data_dir",
    "load_openrouter_models",
    "load_openrouter_market_day",
    "text_llm_table",
    "FEATURE_DESCRIPTIONS",
]

MODELS_FILE = "openrouter_models.csv"
MARKET_FILE = "openrouter_market_day.csv"

#: Engineered columns produced by :func:`text_llm_table` and what they mean.
FEATURE_DESCRIPTIONS = {
    "log10_context_length": "log10 of the maximum context window (tokens)",
    "log10_max_output": "log10 of the top provider's maximum completion tokens",
    "n_supported_parameters": "number of API request parameters the model accepts",
    "supports_reasoning": "1 if the model exposes a reasoning (thinking) mode",
    "supports_tools": "1 if the model supports tool / function calling",
    "supports_structured_outputs": "1 if it can be forced to emit a JSON schema",
    "supports_web_search_options": "1 if web search can be enabled per request",
    "accepts_image": "1 if image input is accepted",
    "accepts_file": "1 if file (e.g. PDF) input is accepted",
    "accepts_audio": "1 if audio input is accepted",
    "accepts_video": "1 if video input is accepted",
    "age_days": "days between the model's catalog creation date and the snapshot",
    "log2_providers": "log2(1 + number of providers serving the model)",
    "open_weights": "1 if the model's weights are openly available",
    "log10_price_prompt": "log10 USD price per million input (prompt) tokens",
    "log10_price_completion": "log10 USD price per million output tokens",
    "ever_top50": "1 if the model appeared in the daily top-50 usage ranking",
}


def find_data_dir(start: str | Path | None = None) -> Path:
    """Locate the repository ``data/`` folder by walking up from ``start``.

    Parameters
    ----------
    start : str or Path, optional
        Folder to start from; defaults to the current working directory, so
        notebooks in ``examples/`` and tests in ``tests/`` both work. Without
        ``start``, the folders above this package's own source file are
        searched as well, so an editable install (``uv sync``) finds the data
        even when Python is started outside the repository.

    Returns
    -------
    pathlib.Path
        The first ``data`` folder, from ``start`` upwards, that contains
        ``openrouter_models.csv``.

    Raises
    ------
    FileNotFoundError
        If no parent folder contains ``data/openrouter_models.csv``.
    """
    here = Path(start or Path.cwd()).resolve()
    folders = [here, *here.parents]
    if start is None:
        package = Path(__file__).resolve().parent
        folders += [package, *package.parents]
    for folder in folders:
        if (folder / "data" / MODELS_FILE).exists():
            return folder / "data"
    raise FileNotFoundError(
        f"Could not find data/{MODELS_FILE} above {here}. Run notebooks from "
        "inside the repository, or build the file with "
        "scripts/build_openrouter_dataset.py."
    )


def load_openrouter_models(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load the catalog extract: one row per OpenRouter model (743 rows).

    Parameters
    ----------
    data_dir : str or Path, optional
        Folder containing ``openrouter_models.csv``; found automatically if
        omitted.

    Returns
    -------
    pandas.DataFrame
        Columns as documented in ``data/README.md``. ``id`` is the primary key.

    Raises
    ------
    FileNotFoundError
        If ``data_dir`` is omitted and no data folder is found, or the CSV
        file does not exist.
    ValueError
        If the ``id`` column has duplicate values.
    """
    import pandas as pd

    folder = Path(data_dir) if data_dir is not None else find_data_dir()
    df = pd.read_csv(folder / MODELS_FILE)
    if df["id"].duplicated().any():
        raise ValueError("Primary key 'id' is not unique in the models file.")
    return df


def load_openrouter_market_day(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load the market-wide daily aggregates (one row per day, 689 rows).

    Parameters
    ----------
    data_dir : str or Path, optional
        Folder containing ``openrouter_market_day.csv``; found automatically
        (via :func:`find_data_dir`) if omitted.

    Returns
    -------
    pandas.DataFrame
        Columns as documented in ``data/README.md``; ``date`` is parsed as a
        datetime and is the primary key.

    Raises
    ------
    FileNotFoundError
        If ``data_dir`` is omitted and no data folder is found, or the CSV
        file does not exist.
    ValueError
        If the ``date`` column has duplicate values.
    """
    import pandas as pd

    folder = Path(data_dir) if data_dir is not None else find_data_dir()
    df = pd.read_csv(folder / MARKET_FILE, parse_dates=["date"])
    if df["date"].duplicated().any():
        raise ValueError("Primary key 'date' is not unique in the market file.")
    return df


def _modalities(value: object) -> list[str]:
    if not isinstance(value, str):
        return []
    return [str(v) for v in json.loads(value)]


def text_llm_table(models: pd.DataFrame) -> pd.DataFrame:
    """Build the modelling table of paid text-generation models.

    Keeps catalog rows that are (1) not a ``:free`` variant, (2) not a
    ``:batch`` variant (a discounted batch-API listing of another model),
    (3) not an alias of another model, (4) produce text only, and (5) have a
    positive completion price and a positive context length. Variants and
    aliases are dropped because they duplicate another catalog model. Each row
    is then described by the engineered columns in
    :data:`FEATURE_DESCRIPTIONS`. All transformations are row-wise
    (logs, indicator flags, date differences), so no statistic is shared across
    rows and the table can be split afterwards without leakage.

    Parameters
    ----------
    models : pandas.DataFrame
        Output of :func:`load_openrouter_models`.

    Returns
    -------
    pandas.DataFrame
        Indexed by model ``id``; identity columns ``name`` and ``author`` are
        kept for interpretation.
    """
    import pandas as pd

    keep = (
        (models["is_free_variant"] == 0)
        & ~models["id"].str.endswith(":batch")
        & (models["is_alias"] == 0)
        & (models["output_modalities"].map(_modalities).map(lambda m: m == ["text"]))
        & (models["price_completion_per_mtok"] > 0)
        & (models["context_length"] > 0)
    )
    m = models.loc[keep].copy()
    inputs = m["input_modalities"].map(_modalities)
    created = pd.to_datetime(m["created_utc"], utc=True)
    snapshot = pd.to_datetime(m["snapshot"], utc=True)

    out = pd.DataFrame(index=m["id"].to_numpy())
    out.index.name = "id"
    out["name"] = m["name"].to_numpy()
    out["author"] = m["author"].to_numpy()
    out["log10_context_length"] = np.log10(m["context_length"].to_numpy(float))
    max_out = m["top_provider_max_completion_tokens"].fillna(0).clip(lower=1)
    out["log10_max_output"] = np.log10(max_out.to_numpy(float))
    for col in (
        "n_supported_parameters",
        "supports_reasoning",
        "supports_tools",
        "supports_structured_outputs",
        "supports_web_search_options",
    ):
        out[col] = m[col].fillna(0).astype(int).to_numpy()
    for kind in ("image", "file", "audio", "video"):
        out[f"accepts_{kind}"] = inputs.map(lambda v, k=kind: int(k in v)).to_numpy()
    out["age_days"] = (snapshot - created).dt.days.to_numpy()
    out["log2_providers"] = np.log2(1 + m["n_providers"].fillna(0).to_numpy(float))
    out["open_weights"] = m["open_weights"].astype(int).to_numpy()
    out["log10_price_prompt"] = np.log10(
        m["price_prompt_per_mtok"].clip(lower=1e-3).to_numpy(float)
    )
    out["log10_price_completion"] = np.log10(
        m["price_completion_per_mtok"].to_numpy(float)
    )
    out["ever_top50"] = (m["usage_days_top50"].fillna(0) > 0).astype(int).to_numpy()
    return out
