import sys
from pathlib import Path
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from feature_engineering import snapshots,NUMERIC,CATEGORICAL,FEATURES
from export_demo import export_bundle

def source_fixture(directory):
    base=dict(highest_education='HE',imd_band='10-20%',age_band='0-35',region='Test',studied_credits=60,num_of_prev_attempts=0,final_result='Pass')
    keys=[dict(id_student=1,code_module='AAA',code_presentation='2020J'),dict(id_student=1,code_module='BBB',code_presentation='2020J')]
    pd.DataFrame([{**base,**key} for key in keys]).to_csv(directory/'studentInfo.csv',index=False)
    pd.DataFrame([{**key,'date_registration':'?','date_unregistration':200} for key in keys]).to_csv(directory/'studentRegistration.csv',index=False)
    pd.DataFrame([{**keys[0],'date':10,'sum_click':3},{**keys[1],'date':10,'sum_click':9},{**keys[0],'date':90,'sum_click':999}]).to_csv(directory/'studentVle.csv',index=False)
    pd.DataFrame([dict(id_assessment=1,code_module='AAA',code_presentation='2020J',assessment_type='TMA',date=20,weight=50),dict(id_assessment=2,code_module='AAA',code_presentation='2020J',assessment_type='TMA',date=180,weight=50),dict(id_assessment=3,code_module='BBB',code_presentation='2020J',assessment_type='TMA',date=20,weight=100),dict(id_assessment=4,code_module='AAA',code_presentation='2020J',assessment_type='Exam',date=30,weight=100)]).to_csv(directory/'assessments.csv',index=False)
    pd.DataFrame([dict(id_student=1,id_assessment=1,date_submitted=10,score=40),dict(id_student=1,id_assessment=2,date_submitted=180,score=100),dict(id_student=1,id_assessment=3,date_submitted=10,score=80),dict(id_student=1,id_assessment=4,date_submitted=30,score=100)]).to_csv(directory/'studentAssessment.csv',index=False)
    pd.DataFrame([dict(code_module=module,code_presentation='2020J',module_presentation_length=240) for module in ['AAA','BBB']]).to_csv(directory/'courses.csv',index=False)

def test_snapshots_keep_course_keys_and_exclude_future_and_exam(tmp_path):
    source_fixture(tmp_path)
    frames=snapshots(tmp_path,(60,120,180,210))
    first=frames[60].set_index('code_module')
    assert first.loc['AAA','total_clicks']==3
    assert first.loc['BBB','total_clicks']==9
    assert first.loc['AAA','avg_score']==40
    assert first.loc['AAA','assessment_count']==1
    assert first.loc['BBB','avg_score']==80
    assert first.loc['AAA','days_since_last_activity']==50
    assert frames[120].set_index('code_module').loc['AAA','total_clicks']==1002
    for frame in frames.values():assert len(frame)==2
    assert 'final_result' not in FEATURES and 'id_student' not in FEATURES

def test_portable_prediction_matches_native_model(tmp_path):
    rng=np.random.default_rng(18)
    frame=pd.DataFrame([{**{c:float(rng.uniform(1,20)) for c in NUMERIC},**{c:'Demo' for c in CATEGORICAL},'final_result':i%2} for i in range(80)])
    model=CatBoostClassifier(iterations=15,depth=3,cat_features=CATEGORICAL,verbose=False,allow_writing_files=False,thread_count=2)
    model.fit(frame[FEATURES],frame.final_result)
    report={'cutoff_day':60,'selected_model':'catboost_test','experiments':[{'cutoff_day':60,'model':'catboost_test','folds':[]}],'holdout':{'accuracy':.5,'balanced_accuracy':.5},'test_rows':20,'selected_cv':{}}
    export_bundle(model,frame,report,tmp_path)
    assert (tmp_path/'predict.py').is_file() and (tmp_path/'model_code.py').is_file()
