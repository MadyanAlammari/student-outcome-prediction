# Student Outcome Prediction

A course-level Pass / Fail research project using the Open University Learning Analytics Dataset (OULAD), Python, scikit-learn, Power BI and Streamlit.

## What the project solves
Combine enrollment, assessment and activity records into a reviewable student-outcome workflow. Features are calculated per student, module and presentation, using only information available by a configurable course day (default: day 60).

## Evaluation status
The earlier README reported 82% / 85% accuracy. Those figures were produced by an evaluation that applied SMOTE before splitting the dataset and are **retired**. The corrected pipeline was rerun on the full source download on 17 December 2026. With features available through course day 60, Random Forest achieved **72.4% holdout accuracy and 71.6% balanced accuracy** on **3,873 enrollments** from students excluded from training. See [complete evaluation metadata](docs/evaluation.json). The new setup is more restrictive than the previous evaluation; the percentages are not directly comparable.

The corrected evaluation:
- Keeps the same student out of both training and holdout groups.
- Groups cross-validation by student as well.
- Fits preprocessing and SMOTE inside each training fold.
- Chooses the model using training cross-validation before evaluating the selected model once on the untouched holdout.
- Writes accuracy, balanced accuracy, per-class precision/recall/F1 and split metadata to `artifacts/metrics.json`.

### Verified full-data run
- 19,406 eligible Pass / Fail enrollments from 18,431 distinct students after scope/cutoff filtering.
- 15,533 training and 3,873 holdout enrollments; zero students overlap between them.
- Model choice used training cross-validation; the untouched holdout evaluated only the selected pipeline.
- Fail recall: 68.3%; Pass recall: 74.8%; macro F1: 0.710.
- Source: Kuzilek, Hlosta & Zdrahal (2015), OULAD, UCI dataset 349, CC BY 4.0, DOI: 10.24432/C5KK69.
- Results apply to this dataset, class selection and day-60 snapshot. This is not prospective production validation or a calibrated risk score.

## Dataset and scope
Download [OULAD from the official UCI dataset page](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset), follow its license, and extract the CSV files into `data/`.
OULAD contains seven CSV tables, more than 32K student-enrollment records and more than 10M activity records. These are source-dataset sizes, **not the count of retained training examples**.

The training pipeline consumes `studentInfo.csv`, `studentVle.csv`, `studentAssessment.csv`, `studentRegistration.csv` and `assessments.csv`. `courses.csv` and `vle.csv` are available in OULAD but are not required by this implementation.
Only Pass / Fail labels are retained; Distinction and Withdrawn are excluded. The population and cutoff should be reviewed before any real-world use. Aggregations retain module and presentation keys. Future scores, activity and withdrawal dates after the cutoff are excluded.

## Run
Use Python 3.12 and a virtual environment from this repository directory:

```bash
python -m venv .venv
# Activate the environment for your operating system.
pip install -r requirements.txt
python student.py --data-dir data --cutoff-day 60
streamlit run app.py
```

Training writes the **complete fitted preprocessing/model pipeline**, feature names, a matching numeric/categorical model-input CSV, a Power BI export and metrics into `artifacts/`. Raw datasets and generated models are excluded from version control. Treat downloaded pickle/joblib models as executable files; use the artifacts you generate yourself.

The app supports lookup by student **and course presentation**, or manual entry of every model feature. Missing artifacts produce setup instructions instead of a traceback. Model probabilities are not calibrated confidence guarantees.

## Power BI
The original [Student.pbix](Student.pbix) remains an academic visualization artifact. Refresh it deliberately against `artifacts/main_df_final_powerbi.csv`; the previous report is not evidence of the new model's accuracy.

## Verification
```bash
pip install pytest
python -m pytest tests -q
```
Tests cover course-isolated aggregations, exclusion of future observations, disjoint student splits and generation of usable inference artifacts. Synthetic test scores are not OULAD results.

## Limitations and next validation
No production deployment or causal impact is claimed. Before using predictions operationally, examine calibration and subgroup performance, and add a temporal or external holdout. SMOTE on encoded categories is a baseline rather than a claim of optimal feature sampling.

## Author
Madyan Alammari · Computer Science, King Abdulaziz University
[LinkedIn](https://www.linkedin.com/in/madyan-alammari/) · [Portfolio](https://madyanalammari.github.io/)
