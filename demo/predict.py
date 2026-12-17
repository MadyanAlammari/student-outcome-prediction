import json,math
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
