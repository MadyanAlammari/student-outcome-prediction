"""Publish aggregate evaluation artifacts and the portable demo after the locked benchmark."""
import json,hashlib,platform,shutil
from pathlib import Path
import joblib,pandas as pd,numpy as np,sklearn,catboost
from sklearn.model_selection import GroupShuffleSplit
from feature_engineering import FEATURES
from export_demo import export_bundle
from build_browser_app import build
ROOT=Path(__file__).resolve().parent
ART=ROOT/'artifacts/fivefold'
report=json.loads((ART/'evaluation.json').read_text())
report['selection_rule']=report['selection_rule'].replace('validation accuracy lower 95% bound', 'descriptive validation stability bound (mean - 1.96 SD/sqrt(5))')
report['stability_bound_note']='A descriptive stability guard, not an independent-sample confidence interval: cross-validation training sets overlap.'
report.update(validation_date='2026-12-17',versions={'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,'scikit_learn':sklearn.__version__,'catboost':catboost.__version__},source_archive_sha256=(hashlib.file_digest(open(ROOT.parents[1]/'tmp/oulad_uci349.zip','rb'),'sha256').hexdigest() if (ROOT.parents[1]/'tmp/oulad_uci349.zip').is_file() else None))
selected=pd.read_parquet(ART/'snapshots'/f"day_{report['cutoff_day']}.parquet")
train_idx,test_idx=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(selected,groups=selected.id_student))
model=joblib.load(ART/'selected_model.pkl')
training=selected.iloc[train_idx]
export_bundle(model,training,report,ROOT/'demo')
if not (ROOT/'docs/evaluation_baseline_day60.json').is_file():shutil.copy2(ROOT/'docs/evaluation.json',ROOT/'docs/evaluation_baseline_day60.json')
(ROOT/'docs/evaluation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
# Save all individual fold results in CSV for simple inspection without Python.
rows=[]
for experiment in report['experiments']:
 for fold in experiment['folds']:rows.append({'cutoff_day':experiment['cutoff_day'],'model':experiment['model'],**fold})
pd.DataFrame(rows).to_csv(ROOT/'docs/fivefold_results.csv',index=False)
build()
print(json.dumps({'selected':report['selected_model'],'day':report['cutoff_day'],'holdout':report['holdout'],'portable_bundle':'verified'}))
