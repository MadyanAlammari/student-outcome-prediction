"""Build a static-hosted, real Streamlit browser app using the verified portable bundle."""
from pathlib import Path
import shutil,json
ROOT=Path(__file__).resolve().parent

def build(destination=None):
    destination=Path(destination) if destination else ROOT/'web'
    destination.mkdir(parents=True,exist_ok=True)
    schema=ROOT/'demo/schema.json'
    if not schema.is_file():raise FileNotFoundError('Train and export demo/schema.json first')
    shutil.copy2(ROOT/'app.py',destination/'app.py')
    (destination/'demo').mkdir(exist_ok=True)
    allowed=['__init__.py','predict.py','schema.json','model_code.py','model_data.json','export_verification.json']
    files={'app.py':{'url':'./app.py'}}
    for name in allowed:
        source=ROOT/'demo'/name
        if source.is_file():
            shutil.copy2(source,destination/'demo'/name)
            files['demo/'+name]={'url':'./demo/'+name}
    options={'entrypoint':'app.py','files':files,'streamlitConfig':{'theme.base':'dark','theme.primaryColor':'#36e4ff','client.toolbarMode':'viewer','browser.gatherUsageStats':False}}
    html='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Student Outcome Prediction | Madyan Alammari</title><meta name="description" content="Try a validated student-outcome prediction model with fictional inputs in an interactive Streamlit application."><link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@stlite/browser@1.14.0/build/stlite.css"><style>html,body{margin:0;min-height:100%;background:#0e1117;color:#fafafa;font:14px system-ui}.topbar{padding:12px 20px;border-bottom:1px solid #283241}.topbar a{color:#36e4ff;text-decoration:none}.topbar span{float:right;color:#aab5c5}#root{min-height:90vh}</style></head><body><div class="topbar"><a href="https://madyanalammari.github.io/">← Madyan Alammari · Portfolio</a><span>Interactive Streamlit app</span></div><div id="root"></div><script type="module">import {mount} from 'https://cdn.jsdelivr.net/npm/@stlite/browser@1.14.0/build/stlite.js';mount(OPTIONS,document.getElementById('root'));</script></body></html>'''.replace('OPTIONS',json.dumps(options))
    (destination/'index.html').write_text(html,encoding='utf-8')
    print('Browser Streamlit app built:',destination)

if __name__=='__main__':build()
