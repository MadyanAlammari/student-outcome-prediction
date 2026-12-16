"""Course-level OULAD training with student-disjoint evaluation and fold-local SMOTE."""
import argparse
import inspect
import json
from pathlib import Path
import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from sklearn.model_selection import GroupShuffleSplit, GridSearchCV, StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
KEYS = ['id_student', 'code_module', 'code_presentation']
NUMERIC = ['total_clicks', 'avg_score', 'days_active', 'withdrew', 'studied_credits', 'num_of_prev_attempts']
CATEGORICAL = ['gender', 'disability', 'region', 'highest_education', 'imd_band', 'age_band']
FEATURES = NUMERIC + CATEGORICAL
FILES = ['studentInfo.csv', 'studentVle.csv', 'studentAssessment.csv', 'studentRegistration.csv', 'assessments.csv']

def build_features(data_dir, cutoff_day=60):
    """One row per enrollment, using observations available by the specified course day."""
    data_dir = Path(data_dir)
    missing = [name for name in FILES if not (data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError('Missing OULAD CSV files in ' + str(data_dir) + ': ' + ', '.join(missing))
    info = pd.read_csv(data_dir / 'studentInfo.csv', na_values=['?'])
    info = info[info.final_result.isin(['Pass', 'Fail'])].copy()
    if info.duplicated(KEYS).any():
        raise ValueError('Duplicate student/course/presentation keys in studentInfo.csv')
    info['final_result'] = info.final_result.map({'Fail': 0, 'Pass': 1})
    registration = pd.read_csv(data_dir / 'studentRegistration.csv', na_values=['?'])
    for column in ['date_registration', 'date_unregistration']:
        registration[column] = pd.to_numeric(registration[column], errors='coerce')
    if registration.duplicated(KEYS).any():
        raise ValueError('Duplicate enrollment keys in studentRegistration.csv')
    registration['withdrew'] = (registration.date_unregistration.notna() & (registration.date_unregistration <= cutoff_day)).astype(int)
    info = info.merge(registration[KEYS + ['withdrew', 'date_registration']], on=KEYS, how='left', validate='one_to_one')
    info = info[info.date_registration.isna() | (info.date_registration <= cutoff_day)].copy()
    clicks, active_days = {}, {}
    for chunk in pd.read_csv(data_dir / 'studentVle.csv', chunksize=250_000, na_values=['?'], usecols=KEYS + ['date', 'sum_click']):
        chunk = chunk[chunk.date.between(0, cutoff_day)]
        for key, value in chunk.groupby(KEYS).sum_click.sum().items():
            clicks[key] = clicks.get(key, 0) + value
        for row in chunk[KEYS + ['date']].drop_duplicates().itertuples(index=False, name=None):
            active_days.setdefault(row[:3], set()).add(row[3])
    info['total_clicks'] = [clicks.get(tuple(row), 0) for row in info[KEYS].itertuples(index=False, name=None)]
    info['days_active'] = [len(active_days.get(tuple(row), set())) for row in info[KEYS].itertuples(index=False, name=None)]
    assessments = pd.read_csv(data_dir / 'assessments.csv', na_values=['?'])
    scores = pd.read_csv(data_dir / 'studentAssessment.csv', na_values=['?'])
    for column in ['date_submitted', 'score']:
        scores[column] = pd.to_numeric(scores[column], errors='coerce')
    scores = scores[scores.date_submitted.le(cutoff_day) & scores.score.notna()]
    scores = scores.merge(assessments[['id_assessment', 'code_module', 'code_presentation']], on='id_assessment', how='left', validate='many_to_one')
    averages = scores.groupby(KEYS, as_index=False).score.mean().rename(columns={'score': 'avg_score'})
    info = info.merge(averages, on=KEYS, how='left', validate='one_to_one')
    info[['total_clicks', 'days_active', 'withdrew']] = info[['total_clicks', 'days_active', 'withdrew']].fillna(0)
    info[CATEGORICAL] = info[CATEGORICAL].fillna('Unknown').astype(str)
    return info[KEYS + FEATURES + ['final_result']].reset_index(drop=True)

def build_pipeline(model):
    numeric = Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)), ('scale', StandardScaler())])
    preprocessor = ColumnTransformer([('numeric', numeric, NUMERIC), ('categories', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL)])
    return Pipeline([('prepare', preprocessor), ('balance', SMOTE(random_state=42, k_neighbors=3)), ('model', model)])

def train(data, output_dir, cutoff_day=60, quick=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if data.final_result.nunique() != 2:
        raise ValueError('Training requires both Pass and Fail examples')
    train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(data[FEATURES], data.final_result, groups=data.id_student))
    training, test = data.iloc[train_idx], data.iloc[test_idx]
    if training.final_result.nunique() != 2 or test.final_result.nunique() != 2:
        raise ValueError('Group split lacks a class; supply a larger representative dataset')
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    metrics = {'evaluation': 'Student-disjoint holdout; preprocessing and SMOTE inside training folds', 'cutoff_day': cutoff_day, 'train_rows': len(training), 'test_rows': len(test), 'overlapping_students': len(set(training.id_student) & set(test.id_student)), 'models': {}}
    lr_parameter = 'model__alpha' if 'alpha' in inspect.signature(LogisticRegression).parameters else 'model__C'
    models = {
        'logistic_regression': (LogisticRegression(max_iter=2000, random_state=42), {lr_parameter: [1.] if quick else [.1, 1, 10]}),
        'random_forest': (RandomForestClassifier(random_state=42, n_jobs=1), {'model__n_estimators': [20] if quick else [100, 150], 'model__max_depth': [8] if quick else [10, None]}),
    }
    best_model, best_cv, chosen = None, -1., None
    for name, (model, params) in models.items():
        search = GridSearchCV(build_pipeline(model), params, cv=cv, scoring='balanced_accuracy', n_jobs=1, error_score='raise')
        search.fit(training[FEATURES], training.final_result, groups=training.id_student)
        metrics['models'][name] = {'cv_balanced_accuracy': float(search.best_score_), 'parameters': search.best_params_}
        if search.best_score_ > best_cv:
            best_model, best_cv, chosen = search.best_estimator_, search.best_score_, name
    # Select with training CV, then evaluate the selected pipeline once on the untouched holdout.
    prediction = best_model.predict(test[FEATURES])
    metrics['selected_model'] = chosen
    metrics['holdout'] = {'accuracy': float(accuracy_score(test.final_result, prediction)), 'balanced_accuracy': float(balanced_accuracy_score(test.final_result, prediction)), 'classification_report': classification_report(test.final_result, prediction, labels=[0, 1], target_names=['Fail', 'Pass'], output_dict=True, zero_division=0)}
    joblib.dump(best_model, output_dir / 'student_model.pkl')
    joblib.dump(FEATURES, output_dir / 'model_features.pkl')
    data[KEYS + FEATURES].to_csv(output_dir / 'main_df_model_input.csv', index=False)
    data.to_csv(output_dir / 'main_df_final_powerbi.csv', index=False)
    metrics['dataset_note'] = 'Metrics describe only the supplied dataset; synthetic smoke tests are not OULAD benchmark results.'
    (output_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    return metrics

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'artifacts')
    parser.add_argument('--cutoff-day', type=int, default=60)
    parser.add_argument('--quick', action='store_true', help='Small grid for smoke tests, not a benchmark')
    args = parser.parse_args()
    if args.cutoff_day < 0:
        parser.error('--cutoff-day must be nonnegative')
    try:
        data = build_features(args.data_dir, args.cutoff_day)
        print(json.dumps(train(data, args.output_dir, args.cutoff_day, args.quick), indent=2))
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, str(error) + '\n')

if __name__ == '__main__':
    main()
