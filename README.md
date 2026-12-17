# Student Outcome Prediction

[**Try the live Streamlit prediction app**](https://madyanalammari.github.io/demos/student-prediction/) · [Evaluation metadata](docs/evaluation.json) · [All 80 fold results](docs/fivefold_results.csv)

A course-level Pass / Fail research project using OULAD, Python, CatBoost, scikit-learn and Streamlit. The public app runs the exported trained model in your browser using Stlite; no account or dataset download is needed. First launch downloads the Python runtime and may take around a minute. Fictional editable profiles are provided, not individual student records.

## Verified result
**87.8% accuracy / 85.2% balanced accuracy on 3,873 held-out enrollments at course day 180.** Five-fold grouped validation: **87.6% ± 0.30%** (fold standard deviation). Mean training–validation gap: **2.02%**. Selected model: `catboost_depth6`.

This is a **day-180 prediction**, later in the course, not an early day-60 prediction. The model estimates Pass versus Fail only; Distinction and Withdrawn are excluded. Model probabilities are not calibrated guarantees.

## Why the previous result was 72.4%
The previous 72.4% accuracy / 71.6% balanced accuracy described a simpler day-60 Random Forest baseline; it was a real result, not a target. Its original metadata is preserved in [the baseline report](docs/evaluation_baseline_day60.json). This revision improves course-specific engagement and assessment features, compares regularized models, and explicitly compares prediction timing. Richer day-60 features reach about 78.6% in training cross-validation; the higher headline result uses later observations. These are different forecasting stages and must not be presented as the same task.

Earlier 82% / 85% figures from a pipeline that oversampled before splitting remain retired. No synthetic score is reported as a real evaluation result.

## Five-fold comparison and selection
The same 19,406 enrollments from 18,431 students and the same student-disjoint holdout are used at days 60, 120, 180 and 210. `StratifiedGroupKFold(n_splits=5)` validates every training enrollment once and prevents a student appearing on both sides of any fold. Identifiers and final outcomes are not input features.

For CatBoost, early stopping uses another student-disjoint split **inside** each training fold; the outer validation fold never selects the iteration count. Preprocessing for the other models is fitted inside each fold. No SMOTE is used in the revised comparison.

The predeclared selection rule chooses the earliest snapshot with a descriptive stability bound above 85%, balanced accuracy at least 82%, and training–validation gap at most 6 percentage points; it then chooses the best CV model at that snapshot. The stability bound is a heuristic, not an independent-sample confidence interval, because fold training sets overlap. The holdout does not choose the model or cutoff.

| Course day | Model | Mean CV accuracy | Fold SD | Train–validation gap |
|---|---|---|---|---|
| 60 | logistic_regression | 77.9% | 0.55% | 0.26% |
| 60 | random_forest | 77.8% | 0.60% | 4.99% |
| 60 | catboost_depth4 | 78.3% | 0.54% | 1.40% |
| 60 | catboost_depth6 | 78.6% | 0.44% | 2.16% |
| 120 | logistic_regression | 82.8% | 0.62% | 0.11% |
| 120 | random_forest | 82.7% | 0.89% | 4.09% |
| 120 | catboost_depth4 | 82.9% | 0.71% | 1.52% |
| 120 | catboost_depth6 | 82.9% | 0.81% | 2.64% |
| 180 | logistic_regression | 86.8% | 0.42% | 0.24% |
| 180 | random_forest | 87.1% | 0.40% | 3.41% |
| 180 | catboost_depth4 | 87.3% | 0.17% | 1.75% |
| 180 | catboost_depth6 | 87.6% | 0.30% | 2.02% |
| 210 | logistic_regression | 87.8% | 0.46% | 0.27% |
| 210 | random_forest | 88.7% | 0.54% | 2.70% |
| 210 | catboost_depth4 | 88.5% | 0.38% | 1.26% |
| 210 | catboost_depth6 | 88.8% | 0.49% | 2.05% |

## Data boundaries
Download the [official UCI OULAD archive](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset) (Kuzilek, Hlosta & Zdrahal, 2015; CC BY 4.0; DOI 10.24432/C5KK69) and extract CSVs into `data/`. The source has seven tables, 32K+ enrollment records and 10M+ activity records; these are source sizes, not retained training counts.

Features preserve student/module/presentation keys. Activity and submitted continuous-assessment scores are restricted to the snapshot day. **Final exam scores are excluded entirely**, including banked exam rows. Cutoffs precede every course end. Submission date is used as a proxy for score availability; the dataset has no grading-publication timestamp. This is retrospective evaluation, not proof that every score was available live at submission time.

## Run locally
Python 3.12 is recommended:

```bash
python -m venv .venv
# Activate .venv for your operating system.
pip install -r requirements.txt
streamlit run app.py
```

The verified portable model ships in `demo/`, so prediction works immediately without retraining or raw student data. To reproduce the full experiment:

```bash
python student.py --data-dir data --days 60 120 180 210
python prepare_release.py
python -m pytest tests -q
```

Full training writes native models and snapshots into ignored `artifacts/fivefold/`; the portable standard-library inference bundle is checked against 150 native predictions before export. `python build_browser_app.py` builds the static browser app in `web/`. Serve `web/` over HTTP rather than opening a local file. Browser deployment uses pinned Stlite 1.14.0 from jsDelivr; initial loading needs internet access.

## What remains to validate
The fixed student-disjoint holdout was already reported in the earlier baseline. Revised selection used training CV only, but it is **not a brand-new external dataset**. An external/temporal evaluation, probability calibration, and subgroup performance checks are still needed before operational use. A small train–validation gap is useful evidence, not proof that all overfitting is impossible. This academic demonstration must not determine student decisions.

## Power BI
[Student.pbix](Student.pbix) is the original academic visualization artifact. It has not been rebuilt to claim the new model metrics; the versioned evaluation JSON/CSV are the authoritative result.

## Author
Madyan Alammari · Computer Science, King Abdulaziz University
[LinkedIn](https://www.linkedin.com/in/madyan-alammari/) · [Portfolio](https://madyanalammari.github.io/)

### Power BI download
[Download the original Student Outcome Power BI report (.pbix) from Google Drive](https://drive.google.com/file/d/1SWJsH6ii8xbqhmR_JN6c-PDJAGoUl3Ky/view?usp=drivesdk). Requires Power BI Desktop; this original visualization is separate from the updated day-180 model evaluation.
