# REBOUND: Formula 1 Post-Pit-Stop Pace Prediction

## Project Objective

**REBOUND** aims to predict the change in a Formula 1 driver's average race pace following a tyre replacement (pit stop), using historical lap performance, tyre compound/stint information, and environmental conditions.

## Prediction Target & Timing

- **Target:** The average pace of the **first two complete racing laps after the out-lap**, relative to the **last three complete racing laps before the pit-in lap**.
- **Prediction Timestamp:** The **end of the out-lap**. All features used for prediction must be strictly available at or before the end of the out-lap to prevent data leakage.

## Training & Evaluation Strategy

| Season(s) | Role | Location |
| :--- | :--- | :--- |
| **2023** | Initial training | `data/raw/2023/` |
| **2024** | Validation | `data/raw/2024/` |
| **2025** | Historical backtesting | `data/raw/2025/` |
| **2023–2025** | Final training after model selection | `data/raw/2023/`–`2025/` |
| **2026** | Completely unseen final evaluation (holdout) | `data/holdout/2026/` |

> **Strict Holdout Rule:** The `2026` dataset must never be inspected or used during development, exploratory analysis, or feature selection.

## Initial Scope & Responsibilities

- **Engineering Scope (this codebase):** Data engineering, schema validation, data cleaning, pit-stop event alignment, feature/target dataset preparation, and reproducible data manifests.
- **Modeling Scope:** All mathematical models and training algorithms will be implemented independently by the student using **NumPy**. No predictive models, model training, TensorFlow, or PyTorch code belong in this pipeline.

## Repository Structure

```text
REBOUND/
├── configs/                # Pipeline and dataset configuration files
├── data/
│   ├── raw/                # Immutable raw data (2023, 2024, 2025)
│   ├── holdout/            # Completely unseen evaluation data (2026)
│   ├── interim/            # Intermediate cleaned/aligned datasets
│   ├── processed/          # Model-ready datasets for NumPy consumption
│   └── manifests/          # Checksums, ingestion logs, and dataset metadata
├── docs/                   # Project context, assumptions, and progress tracking
├── notebooks/              # Exploratory data inspection notebooks
├── reports/
│   └── figures/            # Generated diagnostic plots and figures
├── src/
│   ├── data/               # Ingestion, cleaning, and dataset builders
│   ├── validation/         # Schema, integrity, and anti-leakage checks
│   └── utils/              # Shared helpers (logging, I/O, config loading)
├── tests/                  # Automated unit and validation tests (pytest)
├── README.md
├── requirements.txt
└── .gitignore
```

## Development Workflow (Windows & VS Code)

1. **Activate the virtual environment** in PowerShell:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   In VS Code, select the interpreter at `.venv\Scripts\python.exe`.
2. **Install / sync dependencies** (CPU-only):
   ```powershell
   pip install -r requirements.txt
   ```
3. **Select the Jupyter kernel** (`Python (.venv)` or `rebound-venv`) when running notebooks inside `notebooks/`.
4. **Run tests** before committing changes:
   ```powershell
   pytest
   ```
5. **Preserve raw data**: Never modify files inside `data/raw/` or `data/holdout/`. Write all derived outputs to `data/interim/` or `data/processed/`.
6. **Document decisions**: Record assumptions, data quality findings, and phase milestones in `docs/PROGRESS.md` and `docs/PROJECT_CONTEXT.md`.
