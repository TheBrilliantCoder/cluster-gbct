# COMPREHENSION OF GBCT

## ASSIGNMENT

*Read `docs/checklist.md` for more details tasks.*

| member | sections to do | status | deadline |
| --- | --- | --- | --- |
| 24127441 | Giai đoạn 2: 1, 2 | TODO | 10/12/2026 |
| 24127407 | Giai đoạn 2: 3 | TODO | 10/12/2026 |
| 24127137 | Giai đoạn 3: 1 | TODO | 10/12/2026 |
| 24127441 | Giai đoạn 3: 2 notebook 1 | TODO | 13/12/2026 |
| 24127407 | Giai đoạn 2: 2 notebook 2 | TODO | 13/12/2026 |
| 24127137 | Giai đoạn 3: 1 notebook 3 | TODO | 13/12/2026 |


## PROJECT STRUCTURE

```text
cluster-gbct/
├── README.md                     # Project index: team members, task assignments, setup guide, and Molab / W&B mapping table
├── Report.pdf                    # Final IEEE conference format report (10–15 pages) placed at the root level
├── requirements.txt              # Python 3.9+ dependencies (numpy, scipy, scikit-learn, marimo, wandb, matplotlib, etc.)
├── paper/
│   └── GBCT.pdf                  # Original GBCT paper PDF
├── notebooks/
│   ├── 01_main_experiments.py    # Marimo notebook: Main reproduction (Synthetic, Real, Overlapping, Noise datasets)
│   ├── 02_ablation_study.py      # Marimo notebook: Custom ablation study (e.g., center consistency threshold / noise filtering)
│   └── 03_new_dataset.py         # Marimo notebook: Evaluation & analysis on an external/new dataset
├── src/
│   ├── __init__.py
│   ├── gbct.py                   # Core GBCT implementation from scratch (Coarse/Fine splitting, Center Consistency, Merging)
│   ├── adaptive_gbct.py          # Parameter-free Adaptive GBCT variant (automatic K detection)
│   ├── baselines.py              # Wrappers for baseline algorithms (KM, DBSCAN, DP, SC, AC, etc.)
│   ├── data.py                   # Paper datasets, local CSV, Hugging Face/Kaggle loading and preprocessing
│   ├── metrics.py                # Clustering evaluation metrics (ACC with Hungarian matching, NMI, ARI, Silhouette, etc.)
│   └── utils.py                  # Visualization, random seed setup, and partition checks
└── data/                         # Local storage for small datasets (large datasets hosted on Hugging Face or Kaggle)
    ├── synthetic/
    ├── real/
    ├── overlapping/
    └── noise/
```

*Note: `src/` and `data/` structures will be different when implemented by 24127137.
However, implementation must not fall outside of the folder and contracts of
implementation must be defined clearly so the notebooks can utilize them.*

## SETUP GUIDE

Load paper datasets from `data/` using IDs `A`–`O`, `cell`, `soybean`,
`mushroom`, `overlap1`–`overlap4`, and `noise1`–`noise6`.

```python
from src.data import load_dataset, normalize_data

X, y = load_dataset("data/synthetic/A_y.csv")
X = normalize_data(X, method="none")
```

Benchmark IDs such as `load_dataset("A")` and paths relative to `data/`
such as `load_dataset("synthetic/A_y.csv")` also work.

Soybean uses `data/real/soybean.csv` when available. Otherwise the loader reads
both `soybean_train.csv` and `soybean_test.csv` together before encoding features.

## TESTING GUIDE

See the [GBCT handoff and benchmark guide](docs/README.md) to run the three
pytest cases and generate figures for the synthetic, noise, and overlap datasets.

## MOLAB and W&B
