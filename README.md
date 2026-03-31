# nanodiscoverviz

Self-contained HTML dashboard generator for visualizing nanodiscover training runs. Produces an interactive single-file report with charts for training metrics, evaluation rewards, archive evolution, and solution tree exploration across epochs.

## Quick start

```bash
# From a local run folder
python generate_dashboard.py path/to/run_folder

# Custom output path
python generate_dashboard.py path/to/run_folder --output report.html
```

The run folder must contain epoch subdirectories (`epoch000`, `epoch001`, ...) each with some subset of:
- `training.json` — training loss and metrics
- `sampler.json` — PUCT sampler state (temperature, visit counts)
- `archive.json` — solution archive (states, values, lineage tree)
- `evaluation.json` — rollout rewards, correctness, per-seed stats

## Pulling data from S3

Run archives on S3 can be huge (tens of GB) but the dashboard only needs the 4 JSON files per epoch. `s3_zip_extract.py` reads the ZIP central directory via byte-range requests and extracts only the needed files — no full download required.

```bash
python s3_zip_extract.py s3://bucket/path/to/run.zip [output_dir]
```

This fetches the files in parallel (8 workers) and writes them to `output_dir/` (default: `run_data/`). Then point the dashboard generator at the extracted folder:

```bash
python generate_dashboard.py run_data/erdos-20260328-012101
```

## Dashboard sections

- **Summary cards** — epoch count, best reward, correct rate, archive size
- **Training metrics** — loss curves across epochs
- **Evaluation** — reward distribution, correctness rate, per-seed breakdown, rollout/prompt lengths
- **Archive** — value progression, depth distribution, archive growth
- **Solution tree** — interactive graph (vis-network) with click-to-inspect showing code, value, and lineage for each node

## Dependencies

- Python 3.10+ (stdlib only for `generate_dashboard.py`)
- `boto3` (only for `s3_zip_extract.py`)
