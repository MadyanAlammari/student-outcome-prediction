"""Five-fold student-grouped model comparison; holdout is evaluated only after CV selection."""
import json,inspect,argparse,copy,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold,GroupShuffleSplit
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix,classification_report
from catboost import CatBoostClassifier,Pool
from feature_engineering import snapshots,KEYS,NUMERIC,CATEGORICAL,FEATURES
ROOT=Path(__file__).resolve().parent

def folds_for(data):
    splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
    folds=list(splitter.split(data[FEATURES],data.final_result,groups=data.id_student))
    validation_counts=np.zeros(len(data),dtype=int)
    for train,val in folds:
        assert not set(data.iloc[train].id_student)&set(data.iloc[val].id_student)
        validation_counts[val]+=1
    assert (validation_counts==1).all()
    return folds

def candidates(quick=False):
    preprocess=ColumnTransformer([('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUMERIC),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CATEGORICAL)])
    return {
      'logistic_regression':Pipeline([('prepare',preprocess),('model',LogisticRegression(max_iter=2000,random_state=42))]),
      'random_forest':Pipeline([('prepare',clone(preprocess)),('model',RandomForestClassifier(n_estimators=30 if quick else 250,max_depth=10,min_samples_leaf=12,max_features=.8,random_state=42,n_jobs=4))]),
      'catboost_depth4':CatBoostClassifier(iterations=30 if quick else 700,depth=4,learning_rate=.05,l2_leaf_reg=20,random_strength=1,bootstrap_type='Bernoulli',subsample=.8,loss_function='Logloss',eval_metric='Logloss',cat_features=CATEGORICAL,random_seed=42,thread_count=4,allow_writing_files=False,verbose=False),
      'catboost_depth6':CatBoostClassifier(iterations=30 if quick else 700,depth=6,learning_rate=.04,l2_leaf_reg=25,random_strength=1,bootstrap_type='Bernoulli',subsample=.8,loss_function='Logloss',eval_metric='Logloss',cat_features=CATEGORICAL,random_seed=42,thread_count=4,allow_writing_files=False,verbose=False),
    }

def fit_candidate(template,training,quick=False):
    if isinstance(template,CatBoostClassifier):
        inner_train,inner_stop=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=321).split(training,groups=training.id_student))
        assert not set(training.iloc[inner_train].id_student)&set(training.iloc[inner_stop].id_student)
        stopping=copy.deepcopy(template)
        stopping.fit(training.iloc[inner_train][FEATURES],training.iloc[inner_train].final_result,eval_set=(training.iloc[inner_stop][FEATURES],training.iloc[inner_stop].final_result),early_stopping_rounds=50,use_best_model=True)
        count=max(1,stopping.get_best_iteration()+1)
        fitted=copy.deepcopy(template);fitted.set_params(iterations=count)
        fitted.fit(training[FEATURES],training.final_result)
        return fitted,count
    fitted=clone(template);fitted.fit(training[FEATURES],training.final_result)
    return fitted,None

def summarize_folds(rows):
    summary={}
    for metric in ['train_accuracy','validation_accuracy','validation_balanced_accuracy','validation_macro_f1']:
        values=[r[metric] for r in rows]
        summary[metric+'_mean']=float(np.mean(values));summary[metric+'_std']=float(np.std(values,ddof=1))
    summary['train_validation_gap']=summary['train_accuracy_mean']-summary['validation_accuracy_mean']
    summary['validation_accuracy_lower_95']=summary['validation_accuracy_mean']-1.96*summary['validation_accuracy_std']/np.sqrt(5)
    return summary

def select_experiment(experiments,target=.85):
    # Earliest useful snapshot; never look at the held-out score to choose a stage/model.
    acceptable=[e for e in experiments if e['summary']['validation_accuracy_lower_95']>=target and e['summary']['validation_balanced_accuracy_mean']>=.82 and e['summary']['train_validation_gap']<=.06]
    if acceptable:
        earliest=min(e['cutoff_day'] for e in acceptable)
        return max([e for e in acceptable if e['cutoff_day']==earliest],key=lambda e:e['summary']['validation_accuracy_mean'])
    restrained=[e for e in experiments if e['summary']['train_validation_gap']<=.06]
    return max(restrained or experiments,key=lambda e:e['summary']['validation_accuracy_mean'])

def benchmark(data_dir,output_dir,days=(60,120,180,210),quick=False):
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    cache=output_dir/'snapshots';cache.mkdir(exist_ok=True)
    source_files=['studentInfo','studentRegistration','studentAssessment','assessments','courses','studentVle']
    signature={'feature_code_sha256':hashlib.sha256((ROOT/'feature_engineering.py').read_bytes()).hexdigest(),'days':list(days),'sources':{name:hashlib.file_digest(open(Path(data_dir)/(name+'.csv'),'rb'),'sha256').hexdigest() for name in source_files}}
    manifest=cache/'manifest.json'
    if manifest.is_file() and json.loads(manifest.read_text())==signature and all((cache/f'day_{day}.parquet').is_file() for day in days):
        frames={day:pd.read_parquet(cache/f'day_{day}.parquet') for day in days}
    else:
        frames=snapshots(data_dir,days)
        for day,df in frames.items():df.to_parquet(cache/f'day_{day}.parquet',index=False)
        manifest.write_text(json.dumps(signature,indent=2),encoding='utf-8')
    base=frames[min(days)]
    train_idx,test_idx=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(base,groups=base.id_student))
    assert not set(base.iloc[train_idx].id_student)&set(base.iloc[test_idx].id_student)
    models=candidates(quick)
    experiments=[]
    for day in days:
        data=frames[day]
        assert data[KEYS].equals(base[KEYS])
        training=data.iloc[train_idx].reset_index(drop=True)
        folds=folds_for(training)
        for name,template in models.items():
            rows=[]
            for fold,(fit,val) in enumerate(folds,1):
                fit_data,validation=training.iloc[fit],training.iloc[val]
                model,iterations=fit_candidate(template,fit_data,quick)
                train_prediction=np.asarray(model.predict(fit_data[FEATURES])).ravel()
                prediction=np.asarray(model.predict(validation[FEATURES])).ravel()
                rows.append({'fold':fold,'train_rows':len(fit),'validation_rows':len(val),'overlapping_students':0,'train_accuracy':float(accuracy_score(fit_data.final_result,train_prediction)),'validation_accuracy':float(accuracy_score(validation.final_result,prediction)),'validation_balanced_accuracy':float(balanced_accuracy_score(validation.final_result,prediction)),'validation_macro_f1':float(f1_score(validation.final_result,prediction,average='macro')),'iterations':iterations})
            experiment={'cutoff_day':day,'model':name,'folds':rows,'summary':summarize_folds(rows)}
            experiments.append(experiment)
            (output_dir/'cv_progress.json').write_text(json.dumps(experiments,indent=2),encoding='utf-8')
            print(json.dumps({'day':day,'model':name,**experiment['summary']}),flush=True)
    chosen=select_experiment(experiments)
    frame=frames[chosen['cutoff_day']]
    training=frame.iloc[train_idx];test=frame.iloc[test_idx]
    model,iterations=fit_candidate(models[chosen['model']],training,quick)
    prediction=np.asarray(model.predict(test[FEATURES])).ravel().astype(int)
    report={'evaluation':'5-fold StratifiedGroupKFold on training students, separate group-disjoint holdout','scope':'Pass/Fail enrollments; Distinction and Withdrawn excluded; final exam scores excluded; fixed earliest-snapshot cohort','target_accuracy':.85,'cutoff_day':chosen['cutoff_day'],'selected_model':chosen['model'],'selected_iterations':iterations,'features':FEATURES,'categorical_features':CATEGORICAL,'train_rows':len(training),'test_rows':len(test),'eligible_enrollments':len(frame),'unique_students':frame.id_student.nunique(),'overlapping_students':0,'cv_folds':5,'experiments':experiments,'selected_cv':chosen['summary'],'selection_rule':'Earliest snapshot with descriptive validation stability bound (mean - 1.96 SD/sqrt(5)) >=85%, mean balanced accuracy >=82%, mean train-validation gap <=6pp; otherwise best restrained CV model. Holdout never selects candidates.','holdout':{'accuracy':float(accuracy_score(test.final_result,prediction)),'balanced_accuracy':float(balanced_accuracy_score(test.final_result,prediction)),'macro_f1':float(f1_score(test.final_result,prediction,average='macro')),'confusion_matrix':confusion_matrix(test.final_result,prediction).tolist(),'classification_report':classification_report(test.final_result,prediction,labels=[0,1],target_names=['Fail','Pass'],output_dict=True,zero_division=0)},'holdout_history':'This fixed split was reported in an earlier baseline. New feature/model/horizon choices used only training CV, not repeated holdout selection. A new external or prospective validation is still desirable.','source':'UCI OULAD dataset 349, CC BY 4.0, DOI 10.24432/C5KK69','quick_smoke_test':quick}
    import joblib
    joblib.dump(model,output_dir/'selected_model.pkl')
    (output_dir/'evaluation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('FINAL '+json.dumps({k:report[k] for k in ['cutoff_day','selected_model','selected_cv','holdout']}),flush=True)
    return model,training,report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-dir',type=Path,default=ROOT/'data');p.add_argument('--output-dir',type=Path,default=ROOT/'artifacts'/'fivefold');p.add_argument('--quick',action='store_true');a=p.parse_args();benchmark(a.data_dir,a.output_dir,quick=a.quick)
