from fastapi import FastAPI,HTTPException,UploadFile,File,Form
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from pathlib import Path
import json,time,joblib,sqlite3,io,pandas as pd,numpy as np
from engine import D,train,normalize,synthetic,DBSCAN,TfidfVectorizer
ROOT=Path(__file__).parent
app=FastAPI(title='Grinch Shield',version='1.0')
models={}; category=None

def load():
 global category
 for n in ['Baseline','Stronger','Hardened']:models[n]=joblib.load(D/(n.lower()+'_model.joblib'))
 category=joblib.load(D/'category.joblib')
if not (D/'report.json').exists():train()
load()
class SMS(BaseModel):
 message:str=Field(min_length=1,max_length=4000)
 language:str='Auto Detect'
class Batch(BaseModel):
 messages:list[str]
def language(t):
 for a,b,n in [(0x0b80,0x0bff,'Tamil'),(0x0900,0x097f,'Hindi'),(0x0c00,0x0c7f,'Telugu'),(0x0c80,0x0cff,'Kannada'),(0x0d00,0x0d7f,'Malayalam')]:
  if any(a<=ord(c)<=b for c in t):return n
 return 'English'
@app.get('/api/status')
def status():return json.loads((D/'report.json').read_text())
@app.post('/api/scan')
def scan(s:SMS):
 t=s.message.strip()
 if not t:raise HTTPException(400,'Enter a message first')
 start=time.perf_counter();scores={n:float(m.predict_proba([t])[0,1]) for n,m in models.items()};p=scores['Hardened'];lang=language(t) if s.language=='Auto Detect' else s.language;dis=max(scores.values())-min(scores.values());m=models['Hardened'];f=m.named_steps['features'];x=f.transform([t]);co=m.named_steps['clf'].coef_[0];names=f.get_feature_names_out(); contributions=sorted([(str(names[i]),float(x[0,i]*co[i])) for i in x.indices],key=lambda z:abs(z[1]),reverse=True)[:8];risk='Uncertain' if dis>.35 or lang!='English' else 'High risk' if p>=.75 else 'Medium risk' if p>=.4 else 'Low risk';return {'scores':scores,'score':p,'classification':'Suspected spam' if p>=.5 else 'Likely legitimate','risk':risk,'language':lang,'category':(lambda c: 'Other or unknown suspicious message' if c=='Legitimate' else c)(str(category.predict([t])[0])) if p>=.5 else 'Legitimate','disagreement':dis,'features':contributions,'latency_ms':(time.perf_counter()-start)*1000,'advice':'Verify independently through an official channel; do not share secrets or act on unexpected payment requests.','explanation':'Model features with the largest absolute contribution are shown below. Scores are uncalibrated estimates. Regional-language and synthetic-data results are experimental.'}
@app.post('/api/campaigns')
def campaigns(b:Batch):
 texts=[t.strip()[:4000] for t in b.messages if t.strip()][:200]
 if len(texts)<2:raise HTTPException(400,'Enter at least two fictional messages')
 try:x=TfidfVectorizer(analyzer='char',ngram_range=(3,5)).fit_transform(texts);labels=DBSCAN(eps=.55,min_samples=2,metric='cosine').fit_predict(x)
 except ValueError:raise HTTPException(400,'Messages are too short')
 return {'clusters':[{'id':int(k),'messages':[t for t,l in zip(texts,labels) if l==k]} for k in sorted(set(labels))],'note':'Similarity clusters are not proof of a common sender. -1 means unclustered.'}
@app.post('/api/import')
async def import_data(file:UploadFile=File(...),text_column:str=Form('message'),label_column:str=Form('label'),language_column:str=Form(''),source:str=Form('Manual dataset'),license:str=Form('Unspecified')):
 raw=await file.read(10_000_001)
 if len(raw)>10_000_000:raise HTTPException(400,'Maximum file size 10 MB')
 try:
  f=pd.read_csv(io.BytesIO(raw),sep='\t' if file.filename.endswith('.tsv') else ',',encoding='utf-8-sig');out=normalize(f,text_column,label_column)
  if out.empty:raise ValueError('No valid labels')
  if language_column and language_column in f:out['language']=f.loc[out.index,language_column]
  db=sqlite3.connect(D/'imports.db');db.execute('CREATE TABLE IF NOT EXISTS imports (source TEXT, license TEXT, count INTEGER, filename TEXT)');db.execute('INSERT INTO imports VALUES (?,?,?,?)',(source,license,len(out),file.filename));db.commit();db.close();out.to_csv(D/'imported.csv',index=False);return {'valid':len(out),'invalid':len(f)-len(out),'preview':out.head(5).to_dict('records'),'note':'Validated and stored; not yet used for training.'}
 except Exception as e:raise HTTPException(400,str(e))
@app.get('/api/download/{name}')
def download(name:str):
 files={'log':'grinch_log.csv','report':'report.json','synthetic':'synthetic.csv','splits':'splits.csv'}
 if name not in files:raise HTTPException(404)
 return FileResponse(D/files[name],filename=files[name])
app.mount('/',StaticFiles(directory=ROOT/'static',html=True),name='static')
