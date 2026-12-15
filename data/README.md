# Data

All notebooks use the files in this folder; nothing is downloaded at run time.

## Source and license

The data come from [OpenRouter](https://openrouter.ai) and were collected
through its API only (no web scraping, which OpenRouter's Terms of Service
prohibit) and organized into panels (release `panels_2026-11-24`) before this
project. Raw API responses were stored byte for byte with SHA-256 hashes. Two
groups of endpoints were used, and they come with **different terms**:

1. **Data API** (`/api/v1/datasets/rankings-daily`, `/api/v1/benchmarks`):
   daily top-50 usage rankings, 2025-01-01 to 2026-11-22, and benchmark scores.
   OpenRouter licenses the data returned by the Data API under **CC BY 4.0**.
   In this folder that covers `openrouter_market_day.csv` (built from the daily
   rankings; the open/closed shares use the catalog's open-weights flag), the
   `usage_*` columns, and the benchmark columns of `openrouter_models.csv`.
   * *Source: OpenRouter (openrouter.ai/rankings), as of 2026-11-23. Licensed
     under CC BY 4.0.*
   * Benchmark indices (`aa_*`): *Source: Artificial Analysis
     (artificialanalysis.ai) via OpenRouter (openrouter.ai/rankings).*
   * `or_gpqa_diamond_score`: *Source: OpenRouter evals (openrouter.ai) via
     OpenRouter (openrouter.ai/rankings).*
2. **Public model catalog** (`/api/v1/models` and
   `/api/v1/models/{id}/endpoints`), snapshot of 2026-11-23: all other columns
   of `openrouter_models.csv` (model identity, dates, context and output
   limits, modalities, supported parameters, prices, provider and endpoint
   counts, endpoint uptime, latency and throughput medians). OpenRouter's
   CC BY 4.0 grant covers the Data API, **not** these catalog endpoints, and
   its Terms of Service reserve the rights to the data on its services. These
   factual listing fields are included only so that this non-commercial course
   project can be reproduced; they are not offered under an open license, and
   they will be removed if OpenRouter asks. Including them is our own judgement
   of acceptable educational use, not a license grant: anyone who wants to
   reuse these columns should check OpenRouter's terms first.

The files are a verbatim subset of the release: rows and values are not
changed, only columns are selected. Feature engineering (logs, flags, sample
filters) is done in code, in `ml577.datasets.text_llm_table`, and explained in
`examples/00_dataset_tour.ipynb`.

**What is not included, and why.** The model-by-day usage panel (34,450 rows,
one row per model per day in the top 50) is not redistributed. The ranking
data may be reused with attribution (CC BY 4.0), but the daily rankings must
not be re-offered as a free competing API. This project only needs
per-model summaries (total tokens, days in the top 50, first and last date) and
market-wide daily aggregates, which are included.

**Privacy.** The files contain model-level and market-level data only: no
end-user, prompt or account information.

**Gaps.** The Data API returned no ranking data for 2025-06-15 and
2025-07-15, so `openrouter_market_day.csv` has 689 rows for the 691 days of the
window, and per-model usage summaries do not count those two days.

## Files

| File | Rows | Unit (primary key) |
|---|---|---|
| `openrouter_models.csv` | 743 | catalog model (`id`) |
| `openrouter_market_day.csv` | 689 | day (`date`) |
| `source_inventory.csv` | 14 | table of the source release (`table`) |
| `manifest.json` | – | SHA-256 hash and row count of every input and output file |

### `openrouter_models.csv`: one row per catalog model

All attributes are from the catalog snapshot of 2026-11-23 (`snapshot`), not
history. Empty cells are missing values.

| Column | Type | Meaning |
|---|---|---|
| `id` | text | catalog model id, `developer/model`, unique |
| `canonical_slug` | text | catalog canonical slug (used to match benchmark records) |
| `name` | text | display name |
| `author` | text | part of `id` before the slash (the developer) |
| `is_free_variant` | 0/1 | 1 if `id` ends in `:free` (a free variant of a model) |
| `is_alias` | 0/1 | 1 if `id` starts with `~` (an alias pointing to the latest version) |
| `open_weights` | 0/1 | 1 if the catalog lists a Hugging Face id (weights openly available) |
| `created_utc` | date | date the model was added to the catalog |
| `snapshot` | date | catalog download date (2026-11-23 for every row) |
| `context_length` | integer | maximum context window (tokens) |
| `top_provider_max_completion_tokens` | number | maximum output tokens of the top provider |
| `modality` | text | catalog modality string, e.g. `text+image->text` |
| `input_modalities` | JSON text | list of accepted input types |
| `output_modalities` | JSON text | list of output types |
| `in_default_list` | 0/1 | catalog field `in_default_list` |
| `n_supported_parameters` | integer | number of supported API request parameters |
| `supports_reasoning`, `supports_tools`, `supports_structured_outputs`, `supports_response_format`, `supports_web_search_options` | 0/1 | 1 if that parameter is in the supported parameters |
| `price_prompt_per_mtok`, `price_completion_per_mtok` | number | catalog price of the default provider, USD per million input / output tokens (negative placeholder prices are stored as missing) |
| `n_endpoints` | number | number of public endpoints |
| `n_providers` | number | number of distinct providers serving the model |
| `n_quantizations` | number | number of distinct quantizations offered |
| `ep_uptime_1d_median` | number | median over endpoints of uptime (%) |
| `ep_latency_30m_p50_median` | number | median over text endpoints of the 30-minute median latency to the first token (ms) |
| `ep_throughput_30m_p50_median` | number | median over text endpoints of the 30-minute median throughput (tokens/s) |
| `aa_*_index` (11 columns) | number | Artificial Analysis indices (intelligence, finance and accounting, strategy and ops, legal, healthcare and medical, engineering, economics, cyber, openness, multilingual, decision), matched by canonical slug; best score across configurations when a model has several |
| `or_gpqa_diamond_score` | number | OpenRouter's own GPQA Diamond evaluation score |
| `usage_tokens_top50_total` | number | total tokens over all days on which the model was in the daily top 50 |
| `usage_days_top50` | number | number of days in the daily top 50 |
| `usage_first_date_top50`, `usage_last_date_top50` | date | first and last day in the daily top 50 |

The four `usage_*` columns are missing for models that never entered the top
50 in 2025-01-01 to 2026-11-22; `ever_top50` in the notebooks is defined as
"`usage_days_top50` is not missing".

### `openrouter_market_day.csv`: one row per day

| Column | Meaning |
|---|---|
| `date` | day (UTC) |
| `day_total_tokens` | all tokens that day (top 50 plus the "other" row) |
| `day_other_tokens` | tokens of all models outside the top 50, combined |
| `day_top50_tokens` | sum of tokens of the 50 ranked models |
| `day_top50_min_tokens` | tokens of the 50th model (upper bound for unranked models) |
| `day_n_models` | number of ranked model rows that day |
| `hhi_models_top50` | Herfindahl index: sum of squared shares of the top-50 models |
| `hhi_authors_top50` | sum of squared developer shares within the top 50 |
| `n_authors_top50` | number of developers in the top 50 |
| `share_open_weights` | tokens of open-weight top-50 models / all tokens |
| `share_closed` | tokens of matched top-50 models without open weights / all tokens |
| `share_unmatched` | tokens of top-50 models not matched to the catalog / all tokens |
| `share_free_variants` | tokens of `:free` variants in the top 50 / all tokens |
| `share_other` | tokens of the "other" row / all tokens |
| `n_new_models_top50` | number of models entering the top 50 for the first time |

### `source_inventory.csv`

One row per table of the source release with its unit of observation, primary
key, time span, and size. Notebook 00 uses it to explain how the release is
organized.

## Rebuilding

With a copy of the source release:

```bash
uv run python scripts/build_openrouter_dataset.py --source PATH/TO/panels_2026-11-24
```

The script rewrites the three CSV files and `manifest.json`; the hashes of the
outputs can be compared with the committed manifest.

### Re-collecting from the OpenRouter API

The source release is not public. To build a comparable data set from
scratch, query the same endpoints that the release was built from:

| Endpoint | What it returns | Columns it feeds |
|---|---|---|
| `GET https://openrouter.ai/api/v1/models` | the public model catalog (one record per model) | identity, dates, context and output limits, modalities, supported parameters, prices |
| `GET https://openrouter.ai/api/v1/models/{id}/endpoints` | the provider endpoints of one model | provider and endpoint counts, uptime, latency and throughput medians |
| `/api/v1/datasets/rankings-daily` (Data API) | daily top-50 usage rankings | `usage_*` columns, `openrouter_market_day.csv` |
| `/api/v1/benchmarks` (Data API) | benchmark scores | `aa_*` and `or_gpqa_diamond_score` |

Check OpenRouter's API documentation for the current request format and
whether a key is needed; use only the API, since the Terms of Service prohibit
scraping the website. Keep the attribution lines above, and do not
redistribute the model-by-day ranking panel. A new collection is a different
snapshot (prices, providers and rankings change daily), so it will not match
the committed files or `manifest.json`; the notebooks' numbers refer to the
committed files.
