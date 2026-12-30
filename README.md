# Self-Correction Agent — Version 1 + Clean-Data Guard

Version 1 of the agent (UI + confusion matrix, fixed 15% contamination), plus
a **clean-data guard** so it no longer damages data that was already clean.
Turn **Clean-data guard** off in the sidebar to get version 1 exactly.

## Files

| File | What it is |
|---|---|
| `agent_core.py` | The agent: inject errors, profile, detect, **verify + clean check**, impute, self-correct, evaluate |
| `app.py` | Streamlit web app with the confusion matrix |
| `data.py` | Loads California Housing (scikit-learn, or GitHub fallback) and caches it |
| `requirements.txt` | Libraries to install |

## Setup and run

```bash
python3 -m venv .venv            # Windows: py -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py             # opens http://localhost:8501
```

## The problem with clean data

Version 1 always flags 15% of rows and erases extreme values inside them. On
clean California Housing (10,000 rows, nothing injected) it **changed 1,095
good values**, all of them mistakes. Real data has genuine extremes (a block
with 34 bedrooms per household, a prison with 1,243 occupants per house), and
version 1 can't tell those from errors.

## The solution: clean-data guard

1. **Verify every flag (second opinion).** For each column, a gradient-boosting
   model predicts the value from the *other* columns. A flag is kept only if
   the value disagrees strongly with its own row (residual z > 8). A genuinely
   big house has big rooms *and* many bedrooms, so its row agrees and the flag
   is dropped. An injected error disagrees with its row, so it stays.
2. **Look for evidence of damage before changing anything.**
   - *Blank cells*: something is missing.
   - *Impossible values*: the opposite sign to 95%+ of the column and far from
     the median, e.g. a negative population or a positive longitude in California.
   - *Placeholder codes*: repeated extreme values like 9999 or -999.
3. **Act only on the evidence.**

| Evidence found | What the agent does |
|---|---|
| None | **CLEAN**: changes nothing; lists unusual values for human review |
| Blanks only | Fills the blanks; changes no existing value |
| Impossible values or codes | Erases the verified outliers and fills all gaps |

Unusual-but-possible values are never treated as evidence on their own.

## Results (California Housing, 10,000 rows, average of 3 seeds)

| Scenario | Version 1 | With guard |
|---|---|---|
| Clean data: good values changed (ideal 0) | 1,067 | **0** |
| 5% blanks + 2% outliers: detection F1 | 0.814 | **0.880** |
| 5% blanks + 2% outliers: good values changed | 537 | **307** |
| Outliers only: detection F1 | 0.813 | **0.878** |
| Blanks only: good values changed (ideal 0) | 1,015 | **0** |

Full dataset (20,433 rows): clean-data changes 2,150 → 0; detection
precision 71% → 82%, recall 94% → 95%, F1 0.81 → 0.88. Imputation quality is
unchanged (the self-test loop is the same).

## Clean CSVs in the app

When you upload a clean CSV, the app:
- says **CLEAN, no changes made**, and lets you download it unchanged;
- shows the **review list** of unusual values, with a **Clean it anyway** button;
- offers **Benchmark the agent on your clean data**: it damages a copy on
  purpose, repairs it, and grades it with the confusion matrix. Clean data is
  the only kind with an answer key, so it's the best way to prove the agent works.

In the demo, turn **Inject errors** off to run the clean-data test (version 1
vs guard side by side).

## Known limitation

If the only damage is values that look *possible* (no blanks, nothing
impossible, no codes), the guard calls the data clean. In a test with only
positive-side outliers, it did this, but its review list still contained 89%
of the injected outliers (82% precision). Use **Clean it anyway** in that case.
Numeric columns only; tested with randomly missing values.

## Pipeline

1. **Inject errors** (demo only): 5% blanks, 2% outliers at 5-10 SD; records an answer key.
2. **Profile**: Bowley skew decides each column's strategy order.
3. **Detect**: Isolation Forest (15% contamination) flags rows; robust z-score picks the bad cell.
   - **3b. Verify** (guard): cross-column check drops flags the row agrees with.
   - **3c. Clean check** (guard): clean / blanks only / damaged.
4. **Toolbox**: mean, median, KNN (k = 5), iterative imputation.
5. **Self-test**: hide 5% of known values; roll back a strategy if > 1% of guesses are out of range or it is < 2% better.
6. **Evaluate** (demo/benchmark only): confusion matrix, precision/recall/F1, NRMSE vs baselines.
