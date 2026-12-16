import sys
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from student import build_features, train, FEATURES, NUMERIC, CATEGORICAL

def test_enrollment_keys_cutoff_and_no_future_information(tmp_path):
    base = dict(gender='M', disability='N', region='Test', highest_education='HE', imd_band='10-20%', age_band='0-35', studied_credits=60, num_of_prev_attempts=0, final_result='Pass')
    keys = [dict(id_student=1, code_module='AAA', code_presentation='2020J'), dict(id_student=1, code_module='BBB', code_presentation='2020J')]
    pd.DataFrame([{**base, **k} for k in keys]).to_csv(tmp_path/'studentInfo.csv', index=False)
    pd.DataFrame([{**k, 'date_registration':'?', 'date_unregistration':90} for k in keys]).to_csv(tmp_path/'studentRegistration.csv', index=False)
    pd.DataFrame([{**keys[0], 'date':10, 'sum_click':3}, {**keys[1], 'date':10, 'sum_click':9}, {**keys[0], 'date':90, 'sum_click':999}]).to_csv(tmp_path/'studentVle.csv', index=False)
    pd.DataFrame([dict(id_assessment=1, code_module='AAA', code_presentation='2020J'), dict(id_assessment=2, code_module='BBB', code_presentation='2020J')]).to_csv(tmp_path/'assessments.csv', index=False)
    pd.DataFrame([dict(id_student=1,id_assessment=1,date_submitted=10,score=40),dict(id_student=1,id_assessment=2,date_submitted=10,score=80),dict(id_student=1,id_assessment=1,date_submitted=90,score=100)]).to_csv(tmp_path/'studentAssessment.csv', index=False)
    result=build_features(tmp_path,60).set_index('code_module')
    assert len(result)==2
    assert result.loc['AAA','total_clicks']==3 and result.loc['BBB','total_clicks']==9
    assert result.loc['AAA','avg_score']==40 and result.loc['BBB','avg_score']==80
    assert result.withdrew.eq(0).all()

def test_training_produces_consistent_inference_artifacts(tmp_path):
    rng=np.random.default_rng(23)
    rows=[]
    for student in range(140):
        for module in ['AAA','BBB']:
            row={k:float(rng.uniform(1,20)) for k in NUMERIC}
            row.update({k:'Example' for k in CATEGORICAL})
            row.update(id_student=student,code_module=module,code_presentation='2020J',final_result=student%2,withdrew=0)
            rows.append(row)
    data=pd.DataFrame(rows)
    metrics=train(data,tmp_path,quick=True)
    assert metrics['overlapping_students']==0
    assert (tmp_path/'main_df_model_input.csv').is_file()
    model=joblib.load(tmp_path/'student_model.pkl')
    frame=pd.read_csv(tmp_path/'main_df_model_input.csv')
    assert len(model.predict(frame[FEATURES]))==len(frame)
    assert model.named_steps['balance'].__class__.__name__=='SMOTE'
