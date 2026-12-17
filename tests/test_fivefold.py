import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark import folds_for,select_experiment
from feature_engineering import FEATURES,NUMERIC,CATEGORICAL

def test_exactly_five_folds_and_no_student_overlap():
    data=pd.DataFrame([{**{c:1. for c in NUMERIC},**{c:'Demo' for c in CATEGORICAL},'id_student':student,'final_result':student%2} for student in range(60) for _ in range(2)])
    folds=folds_for(data)
    assert len(folds)==5
    seen=[]
    for train,val in folds:
        assert not set(data.iloc[train].id_student)&set(data.iloc[val].id_student)
        seen.extend(val.tolist())
    assert sorted(seen)==list(range(len(data)))

def test_selection_uses_earliest_qualified_cv_not_highest_training_score():
    def experiment(day,score,gap):
        return {'cutoff_day':day,'summary':{'validation_accuracy_lower_95':score-.005,'validation_balanced_accuracy_mean':score-.02,'train_validation_gap':gap,'validation_accuracy_mean':score}}
    options=[experiment(60,.79,.01),experiment(120,.87,.12),experiment(180,.87,.02),experiment(210,.92,.03)]
    assert select_experiment(options)['cutoff_day']==180
