# Codebase

This folder contains a self-contained, reproducible pipeline for concept correlation factor computation with preprocessed caches.

## Structure
- `preprocess_cache.py`: Build and load caches (stock→concept mappings, concept return matrix, indices). Default data paths point to files in this folder.
- `final.py`: Experiment harness and batch processing using the cache-accelerated engine.
- `11_所有个股每日全部概念数据.pkl`: Per-stock-per-date concept assignments (large; not tracked in git).
- `11_所有概念每日平均涨跌幅.pkl`: Per-date concept average returns (may be omitted in git if large).
- `sz000902.csv`: Example stock CSV.
- `cache/`: Auto-created folder holding generated caches.

## Requirements
Create a virtual environment and install dependencies:

```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Build caches
The first run may build caches automatically. You can pre-build:

```bash
python preprocess_cache.py build
```

Other commands:
- `python preprocess_cache.py info` — show cache info
- `python preprocess_cache.py clear` — clear caches

## Run experiments (final.py)
Scaling experiment producing metrics and plots:

```bash
python final.py \
  --experiment scaling \
  --n-list 5,10 \
  --threads-list 1,2,4,8 \
  --runs 3 \
  --outdir codebase/results/exp_01 \
  --stock-path codebase/sz000902.csv
```

Batch process multiple CSVs in a directory (mimic per-stock outputs):

```bash
python final.py \
  --experiment batch \
  --stock-dir path/to/csv_dir \
  --stock-dir-limit 100 \
  --n 5 \
  --threads 8 \
  --save-dir codebase/output_results
```

Outputs per stock:
- `{code}_因子计算结果.csv`
- `{code}_因子数据.csv`

## Notes
- Numba is used for batched correlation with population std (ddof=0). It yields performance while matching Pearson r up to small FP differences.
- Threading: Numba threads are set on first computation; use separate runs for different thread counts.

## Datasets
- The large dataset files are not committed to the repository to comply with GitHub's 100MB file limit. Place these files in this folder before running:
  - `11_所有个股每日全部概念数据.pkl` (≈268MB)
  - `11_所有概念每日平均涨跌幅.pkl`
- Optionally use Git LFS for large files.


