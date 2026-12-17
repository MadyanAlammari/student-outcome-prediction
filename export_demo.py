"""Export the fitted model to a standard-library-only prediction bundle."""
import json
import importlib.util
from pathlib import Path
import numpy as np
from sklearn.pipeline import Pipeline
from catboost import CatBoostClassifier,Pool
from feature_engineering import NUMERIC,CATEGORICAL,FEATURES

PREDICT_SOURCE='''import json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SCHEMA=json.loads((ROOT/'schema.json').read_text(encoding='utf-8'))

def predict_probability(values):
    numeric=[float(values[n]) for n in SCHEMA['numeric']]
    categorical=[str(values[n]) for n in SCHEMA['categorical']]
    if SCHEMA['kind']=='catboost':
        from .model_code import apply_catboost_model
        raw=float(apply_catboost_model(numeric,categorical))
        return 1/(1+math.exp(-max(-700,min(700,raw))))
    data=json.loads((ROOT/'model_data.json').read_text(encoding='utf-8'))
    transformed=[(v-m)/s for v,m,s in zip(numeric,data['mean'],data['scale'])]
    for value,options in zip(categorical,data['categories']):transformed.extend(float(value==option) for option in options)
    if SCHEMA['kind']=='logistic_regression':
        raw=data['intercept']+sum(v*w for v,w in zip(transformed,data['coefficients']))
        return 1/(1+math.exp(-max(-700,min(700,raw))))
    probabilities=[]
    for tree in data['trees']:
        node=0
        while tree['left'][node]!=-1:
            node=tree['left'][node] if transformed[tree['feature'][node]]<=tree['threshold'][node] else tree['right'][node]
        probabilities.append(tree['probability'][node])
    return sum(probabilities)/len(probabilities)
'''

def export_bundle(model,training,report,output_dir):
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    selected=next(e for e in report['experiments'] if e['cutoff_day']==report['cutoff_day'] and e['model']==report['selected_model'])
    schema={'cutoff_day':report['cutoff_day'],'model_name':report['selected_model'],'numeric':NUMERIC,'categorical':CATEGORICAL,'holdout':report['holdout'],'test_rows':report['test_rows'],'cv':report['selected_cv'],'folds':selected['folds'],'options':{c:sorted(training[c].astype(str).unique().tolist()) for c in CATEGORICAL}}
    if isinstance(model,CatBoostClassifier):
        schema['kind']='catboost'
        model.save_model(str(output/'model_code.py'),format='python',pool=Pool(training[FEATURES],training.final_result,cat_features=CATEGORICAL))
    else:
        preprocess=model.named_steps['prepare'];numeric=preprocess.named_transformers_['num'];estimator=model.named_steps['model']
        data={'mean':numeric.named_steps['scale'].mean_.tolist(),'scale':numeric.named_steps['scale'].scale_.tolist(),'categories':[list(map(str,c)) for c in preprocess.named_transformers_['cat'].categories_]}
        if hasattr(estimator,'estimators_'):
            schema['kind']='random_forest';data['trees']=[]
            for child in estimator.estimators_:
                tree=child.tree_;prob=tree.value[:,0,1]/tree.value[:,0,:].sum(axis=1)
                data['trees'].append({'left':tree.children_left.tolist(),'right':tree.children_right.tolist(),'feature':tree.feature.tolist(),'threshold':tree.threshold.tolist(),'probability':prob.tolist()})
        else:
            schema['kind']='logistic_regression';data.update(coefficients=estimator.coef_[0].tolist(),intercept=float(estimator.intercept_[0]))
        (output/'model_data.json').write_text(json.dumps(data,separators=(',',':')),encoding='utf-8')
    presets={}
    for label,frame in [('Stronger recent progress',training[training.final_result.eq(1)]),('Lower recent progress',training[training.final_result.eq(0)]),('Mixed progress',training)]:
        values={c:float(frame[c].median()) for c in NUMERIC}
        values.update({c:str(frame[c].mode().iloc[0]) for c in CATEGORICAL})
        # These are aggregate medians/modes, not an actual student's row.
        presets[label]=values
    schema['presets']=presets
    (output/'schema.json').write_text(json.dumps(schema,indent=2),encoding='utf-8')
    (output/'predict.py').write_text(PREDICT_SOURCE,encoding='utf-8')
    (output/'__init__.py').write_text('"""Repository-owned portable inference bundle."""\n',encoding='utf-8')
    # Load as a distinct package so a cached older module cannot accidentally validate the export.
    import sys
    package='export_parity_bundle'
    spec=importlib.util.spec_from_file_location(package,output/'__init__.py',submodule_search_locations=[str(output)])
    module=importlib.util.module_from_spec(spec);sys.modules[package]=module;spec.loader.exec_module(module)
    portable=__import__(package+'.predict',fromlist=['predict_probability'])
    sample=training.sample(n=min(150,len(training)),random_state=77)
    actual=model.predict_proba(sample[FEATURES])[:,1]
    exported=np.array([portable.predict_probability(row) for row in sample.to_dict(orient='records')])
    error=float(np.max(np.abs(actual-exported)))
    assert error<1e-7, f'Portable model differs from native model: {error}'
    (output/'export_verification.json').write_text(json.dumps({'checked_rows':len(sample),'max_probability_difference':error,'native_model':report['selected_model'],'data_note':'Public profiles contain aggregate medians/modes only; no student-level records are exported.'},indent=2),encoding='utf-8')
    print('Portable Streamlit bundle verified; max probability difference:',error,flush=True)
    return schema
