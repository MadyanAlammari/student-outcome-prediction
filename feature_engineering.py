"""Snapshot features available by each course day; never uses final grades as inputs."""
from pathlib import Path
import numpy as np
import pandas as pd

KEYS=['id_student','code_module','code_presentation']
NUMERIC=['studied_credits','num_of_prev_attempts','registration_day',
 'total_clicks','days_active','active_weeks','days_since_last_activity',
 'clicks_last_7','clicks_last_14','clicks_last_28','activity_recent_fraction',
 'clicks_per_active_day','assessment_count','assessment_due_count','submission_fraction',
 'avg_score','weighted_score','last_score','score_std','score_trend','assessment_fail_count','mean_lateness','has_assessment']
CATEGORICAL=['code_module','presentation_season','highest_education','imd_band','age_band','region']
FEATURES=NUMERIC+CATEGORICAL

def snapshots(data_dir,days=(60,120,180,210)):
    data_dir=Path(data_dir)
    frames={name:pd.read_csv(data_dir/(name+'.csv'),na_values=['?']) for name in ['studentInfo','studentRegistration','studentAssessment','assessments','courses']}
    info=frames['studentInfo']; reg=frames['studentRegistration']; meta=frames['assessments']
    if info.duplicated(KEYS).any() or reg.duplicated(KEYS).any():raise ValueError('Duplicate enrollment keys')
    minimum_length=pd.to_numeric(frames['courses'].module_presentation_length).min()
    if max(days)>=minimum_length:raise ValueError('A cutoff reaches or exceeds a course end; use a pre-completion snapshot')
    for field in ['date_registration','date_unregistration']:reg[field]=pd.to_numeric(reg[field],errors='coerce')
    info=info[info.final_result.isin(['Pass','Fail'])].copy()
    info['final_result']=info.final_result.map({'Fail':0,'Pass':1})
    info=info.merge(reg[KEYS+['date_registration']],on=KEYS,validate='one_to_one',how='left')
    # Freeze the cohort at the earliest horizon so every comparison uses identical records and splits.
    info=info[info.date_registration.isna()|info.date_registration.le(min(days))].copy()
    info['registration_day']=info.date_registration.fillna(0)
    info['presentation_season']=info.code_presentation.str[-1]
    info[CATEGORICAL]=info[CATEGORICAL].fillna('Unknown').astype(str)
    scores=frames['studentAssessment'].copy()
    for field in ['score','date_submitted']:scores[field]=pd.to_numeric(scores[field],errors='coerce')
    scores=scores.merge(meta[['id_assessment','code_module','code_presentation','assessment_type','date','weight']],on='id_assessment',validate='many_to_one')
    # Final exam outcomes are deliberately excluded, including banked exam rows.
    scores=scores[scores.assessment_type.ne('Exam') & scores.score.notna()].copy()
    scores['weight']=pd.to_numeric(scores.weight,errors='coerce').fillna(0)
    scores['date']=pd.to_numeric(scores.date,errors='coerce')
    scores['lateness']=(scores.date_submitted-scores.date).clip(lower=0).fillna(0)
    scores['weighted_points']=scores.score*scores.weight
    scores['failed']=scores.score.lt(40).astype(int)
    parts=[]
    for chunk in pd.read_csv(data_dir/'studentVle.csv',chunksize=300_000,na_values=['?'],usecols=KEYS+['date','sum_click']):
        chunk=chunk[chunk.date.between(0,max(days))]
        parts.append(chunk.groupby(KEYS+['date'],as_index=False).sum_click.sum())
    activity=pd.concat(parts,ignore_index=True).groupby(KEYS+['date'],as_index=False).sum_click.sum()
    del parts
    output={}
    for cutoff in days:
        result=info.copy()
        seen=activity[activity.date.le(cutoff)].copy()
        seen['week']=(seen.date//7).astype(int)
        for interval in [7,14,28]:seen['clicks_last_'+str(interval)]=seen.sum_click.where(seen.date.gt(cutoff-interval),0)
        summary=seen.groupby(KEYS).agg(total_clicks=('sum_click','sum'),days_active=('date','nunique'),active_weeks=('week','nunique'),last_day=('date','max'),clicks_last_7=('clicks_last_7','sum'),clicks_last_14=('clicks_last_14','sum'),clicks_last_28=('clicks_last_28','sum')).reset_index()
        result=result.merge(summary,on=KEYS,how='left',validate='one_to_one')
        result['days_since_last_activity']=cutoff-result.last_day.fillna(0)
        result['activity_recent_fraction']=result.clicks_last_28/result.total_clicks.replace(0,np.nan)
        result['clicks_per_active_day']=result.total_clicks/result.days_active.replace(0,np.nan)
        observed=scores[scores.date_submitted.le(cutoff)].sort_values('date_submitted')
        aggregate=observed.groupby(KEYS).agg(assessment_count=('score','size'),avg_score=('score','mean'),score_std=('score','std'),first_score=('score','first'),last_score=('score','last'),weighted_points=('weighted_points','sum'),completed_weight=('weight','sum'),assessment_fail_count=('failed','sum'),mean_lateness=('lateness','mean')).reset_index()
        aggregate['weighted_score']=aggregate.weighted_points/aggregate.completed_weight.replace(0,np.nan)
        aggregate['score_trend']=aggregate.last_score-aggregate.first_score
        result=result.merge(aggregate,on=KEYS,how='left',validate='one_to_one')
        due=meta[meta.assessment_type.ne('Exam') & pd.to_numeric(meta.date,errors='coerce').le(cutoff)].groupby(['code_module','code_presentation']).size().rename('assessment_due_count').reset_index()
        result=result.merge(due,on=['code_module','code_presentation'],how='left',validate='many_to_one')
        result['submission_fraction']=(result.assessment_count/result.assessment_due_count.replace(0,np.nan)).clip(upper=1)
        result['has_assessment']=result.assessment_count.fillna(0).gt(0).astype(int)
        result[NUMERIC]=result[NUMERIC].replace([np.inf,-np.inf],np.nan).fillna(0)
        result=result[KEYS+[f for f in FEATURES if f not in KEYS]+['final_result']].sort_values(KEYS).reset_index(drop=True)
        output[cutoff]=result
    return output
