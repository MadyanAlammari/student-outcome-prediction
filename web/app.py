"""Public prediction interface. Only fictional inputs are accepted by this portfolio demo."""
from pathlib import Path
import json
import math
import streamlit as st

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='Student Outcome Prediction',page_icon='🎓',layout='centered')
st.title('Student Outcome Prediction')
st.caption('Explore a trained model with fictional student profiles. No sign-in or personal records required.')
if not (ROOT/'demo/schema.json').is_file():
    st.info('The demo bundle is missing. Run python student.py to train, validate and export it.')
    st.stop()
from demo.predict import predict_probability
schema=json.loads((ROOT/'demo/schema.json').read_text(encoding='utf-8'))
cutoff=schema['cutoff_day']
st.info(f'Prediction timing: day {cutoff} of the course. Inputs must describe only what was known by that day. This predicts Pass / Fail; other outcomes are outside its scope.')
a,b,c=st.columns(3)
a.metric('Held-out accuracy',f"{schema['holdout']['accuracy']:.1%}")
b.metric('Balanced accuracy',f"{schema['holdout']['balanced_accuracy']:.1%}")
c.metric('Validation folds','5')
profile=st.selectbox('Choose a fictional starting profile',list(schema['presets']))
values=dict(schema['presets'][profile])
labels={
 'avg_score':'Average assessment score','weighted_score':'Weighted assessment score','last_score':'Latest assessment score',
 'total_clicks':'Learning-platform clicks so far','days_active':'Days with learning activity','days_since_last_activity':'Days since last activity',
 'assessment_count':'Assessments submitted','assessment_due_count':'Assessments due by the prediction day',
 'studied_credits':'Studied credits','num_of_prev_attempts':'Previous attempts','registration_day':'Registration day relative to course start',
 'active_weeks':'Weeks with activity','clicks_last_7':'Clicks in the last 7 days','clicks_last_14':'Clicks in the last 14 days','clicks_last_28':'Clicks in the last 28 days',
 'activity_recent_fraction':'Fraction of clicks in the last 28 days','clicks_per_active_day':'Clicks per active day',
 'submission_fraction':'Fraction of due assessments submitted','score_std':'Assessment-score standard deviation',
 'score_trend':'Latest minus first assessment score','assessment_fail_count':'Assessments scoring below 40','mean_lateness':'Mean submission lateness in days','has_assessment':'Any assessment submitted (0 or 1)',
 'code_module':'Course module','presentation_season':'Course start season','highest_education':'Highest education','imd_band':'Area deprivation band','age_band':'Age band','region':'Region',
}
primary=['code_module','avg_score','weighted_score','last_score','total_clicks','days_active','days_since_last_activity','assessment_count','assessment_due_count']

def field(name):
    label=labels.get(name,name.replace('_',' ').title())
    if name in schema['categorical']:
        options=schema['options'][name]
        values[name]=st.selectbox(label,options,index=options.index(values[name]) if values[name] in options else 0,key=profile+'_'+name)
        return
    default=float(values[name])
    lower=-365. if name=='registration_day' else -100. if name=='score_trend' else 0.
    upper=100. if name in ['avg_score','weighted_score','last_score','score_std','score_trend'] else 1. if name in ['activity_recent_fraction','submission_fraction','has_assessment'] else float(cutoff+1) if name in ['days_active','days_since_last_activity'] else None
    default=max(lower,default)
    if upper is not None:default=min(upper,default)
    values[name]=st.number_input(label,min_value=lower,max_value=upper,value=default,step=1.,key=profile+'_'+name)

with st.form('prediction'):
    st.subheader('Try a profile')
    for name in primary:field(name)
    with st.expander('All remaining model inputs'):
        st.caption('These start from aggregate-derived fictional presets. You can edit every input; no hidden student record is used.')
        for name in schema['numeric']+schema['categorical']:
            if name not in primary:field(name)
    submitted=st.form_submit_button('Predict outcome',type='primary')
if submitted:
    invalid=any(not math.isfinite(float(values[f])) for f in schema['numeric'])
    if invalid:
        st.error('Please enter finite numeric values.')
    elif any(values['clicks_last_'+str(n)]>values['total_clicks'] for n in [7,14,28]):
        st.error('Recent click counts cannot exceed total clicks. Check the remaining inputs.')
    elif not values['clicks_last_7']<=values['clicks_last_14']<=values['clicks_last_28']:
        st.error('Recent clicks must increase from 7 days to 14 days to 28 days.')
    else:
        probability=predict_probability(values)
        outcome='Pass' if probability>=.5 else 'Fail'
        st.success('Predicted outcome: '+outcome)
        st.metric('Model probability of Pass',f'{probability:.1%}')
        st.caption('A model probability is an estimate, not a guarantee. This demonstration is not an academic decision system.')
        with st.expander('Inputs used for this prediction'):st.json(values)
with st.expander('How was the model checked?'):
    st.write(f"Model: {schema['model_name']}. Snapshot: day {cutoff}. Holdout: {schema['test_rows']:,} enrollment records from students excluded from training.")
    st.write(f"Five-fold validation accuracy: {schema['cv']['validation_accuracy_mean']:.1%} ± {schema['cv']['validation_accuracy_std']:.1%} (standard deviation across folds).")
    st.write(f"Average training–validation gap: {schema['cv']['train_validation_gap']:.1%}. The same student never appears in both training and validation in a fold.")
    st.table([{'Fold':r['fold'],'Train accuracy':f"{r['train_accuracy']:.1%}",'Validation accuracy':f"{r['validation_accuracy']:.1%}",'Shared students':r['overlapping_students']} for r in schema['folds']])
    st.caption('The prediction horizon and model were chosen from training cross-validation. The fixed holdout had an earlier baseline report; independent future validation is still needed.')
st.link_button('Source code and evaluation report','https://github.com/MadyanAlammari/student-outcome-prediction')
st.caption('Data source: Kuzilek, Hlosta & Zdrahal (2015), OULAD, UCI dataset 349, CC BY 4.0. The editable profiles shown here are fictional.')
