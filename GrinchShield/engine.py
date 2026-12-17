from pathlib import Path
import pandas as pd,numpy as np,json,hashlib,unicodedata,time,io,zipfile,urllib.request,re
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score
from sklearn.cluster import DBSCAN
import joblib
D=Path(__file__).parent/'data'; D.mkdir(exist_ok=True)
URL='https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip'
# Fictional, inert examples; not a substitute for the UCI benchmark.
examples={
'Banking scam':['A message claims your fictional bank account is locked and asks for secret credentials.','An alleged bank officer requests your PIN.','A fake bank notice demands verification of a password.'],
'Prize or lottery scam':['You have won a fictional prize; a fee is requested.','A lottery notice claims a cash reward requires an advance charge.','A contest message promises an unclaimed jackpot.'],
'KYC scam':['A fictional KYC update requests confidential identity information.','An unverified notice threatens suspension unless KYC is renewed.','A message demands a secret code for KYC verification.'],
'Delivery scam':['A supposed parcel service requests an unexpected delivery fee.','A fake courier notice asks for card details.','An alleged shipping service claims your parcel is held for payment.'],
'Job scam':['A fictional recruiter requests a registration fee for a job.','An unsolicited job offer promises guaranteed income after payment.','A supposed employer requests money before an interview.'],
'Investment scam':['An unknown promoter promises guaranteed investment returns.','A fictional investment club demands an advance deposit.','A message claims risk free profits from a secret trading scheme.'],
'Loan scam':['A supposed lender requests an upfront loan fee.','An unsolicited loan notice promises approval without checks for payment.','A fake finance agent asks for a processing charge before disbursement.'],
'Government impersonation':['An alleged public office demands an unexpected fine.','A fictional government agent threatens arrest unless paid.','A supposed tax officer requests secret banking details.'],
'Customer-support impersonation':['A fake support agent asks for remote access.','An unsolicited help desk requests a password.','A supposed technician demands a fee to fix an invented problem.'],
'Account-security scam':['An unknown sender requests an account recovery code.','A fake security warning demands login credentials.','An alleged administrator threatens account closure unless a secret is shared.'],
'Payment-related scam':['A stranger requests an unexpected transfer to release funds.','A fake invoice demands immediate payment.','A suspicious refund notice asks for card credentials.']}
ham=['Meet me at the library after class.','Dinner is ready at home.','The meeting is moved to Tuesday.','Please bring your notebook tomorrow.','Your appointment is confirmed for Monday.','Happy birthday and have a great day.','I will call you after lunch.','The bus arrives at eight.','Our project review is scheduled for Friday.','The shop closes at six.','Please send the assignment to our group.','Your library book is due next week.','We are going to the park today.','The team practice starts at five.','Thanks for helping with the presentation.','I have reached the station safely.','The lecture notes are on the portal.','Can we meet for coffee tomorrow?','Your order is ready for collection at the store.','The weather is pleasant this morning.','The school holiday begins next week.','Please water the plants this evening.','I bought groceries on the way home.','The train is delayed by ten minutes.','Our class starts at nine.','Your receipt is available in your account.','The doctor appointment was rescheduled.','We finished the report yesterday.','Please check the timetable for tomorrow.','I left my umbrella at home.','The package arrived at reception.','See you at the football match.','I will bring snacks for the meeting.']
regional=[('Tamil','உங்கள் ரகசிய குறியீட்டை கேட்கும் போலி வங்கி செய்தி','நாளை வகுப்பில் சந்திப்போம்'),('Hindi','नकली बैंक संदेश गुप्त पिन मांगता है','कल स्कूल में मिलते हैं'),('Telugu','నకిలీ బ్యాంకు సందేశం రహస్య కోడ్ అడుగుతుంది','రేపు తరగతిలో కలుద్దాం'),('Kannada','ನಕಲಿ ಬ್ಯಾಂಕ್ ಸಂದೇಶ ರಹಸ್ಯ ಸಂಖ್ಯೆ ಕೇಳುತ್ತದೆ','ನಾಳೆ ತರಗತಿಯಲ್ಲಿ ಭೇಟಿಯಾಗೋಣ'),('Malayalam','വ്യാജ ബാങ്ക് സന്ദേശം രഹസ്യ കോഡ് ചോദിക്കുന്നു','നാളെ ക്ലാസിൽ കാണാം'),('Tamil-English','போலி bank message asks for PIN','நாளை class meeting'),('Hindi-English','नकली bank message asks for password','कल class meeting है')]
def synthetic():
 rows=[(t,1,'English',c) for c,ts in examples.items() for t in ts]+[(t,0,'English','Legitimate') for t in ham]
 for l,s,h in regional: rows.extend([(s,1,l,'Banking scam'),(h,0,l,'Legitimate')])
 return pd.DataFrame(rows,columns=['message','label','language','category'])
def parse(path):
 raw=Path(path).read_bytes(); txt=raw.decode('utf-8-sig',errors='replace'); rows=[]
 for line in txt.splitlines():
  a=line.split('\t',1)
  if len(a)==2 and a[0].lower() in ['ham','spam']:rows.append((a[1],int(a[0].lower()=='spam')))
 if rows:return pd.DataFrame(rows,columns=['message','label'])
 f=pd.read_csv(io.StringIO(txt)); return normalize(f)
def normalize(f,text=None,label=None):
 text=text or next((c for c in f if c.lower() in ['message','text','sms','v2']),None); label=label or next((c for c in f if c.lower() in ['label','class','category','v1']),None)
 if not text or not label:raise ValueError('Select valid text and label columns')
 out=pd.DataFrame({'message':f[text],'label':f[label].astype(str).str.lower().str.strip().map({'ham':0,'spam':1,'0':0,'1':1,'legitimate':0})});return out.dropna()
def acquire():
 b=urllib.request.urlopen(URL,timeout=20).read(); (D/'uci-original.zip').write_bytes(b)
 z=zipfile.ZipFile(io.BytesIO(b)); name=next(n for n in z.namelist() if n.endswith('SMSSpamCollection'));(D/'SMSSpamCollection').write_bytes(z.read(name))
def variations(t):
 # Non-adaptive, bounded defensive perturbations; only applied to local datasets.
 return [t.swapcase(), '  '.join(t.split()),unicodedata.normalize('NFD',t),t.rstrip('.')+' .']
CATS=['Case variation','Whitespace','Unicode normalization','Punctuation / wording proxy']
def pipe(char=False):
 v=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True) if not char else FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)),('char',TfidfVectorizer(analyzer='char',ngram_range=(3,5),sublinear_tf=True,max_features=60000))]);return Pipeline([('features',v),('clf',LogisticRegression(max_iter=500,class_weight='balanced',random_state=42))])
def train():
 s=synthetic();s.to_csv(D/'synthetic.csv',index=False); p=D/'SMSSpamCollection'; f=parse(p) if p.exists() else s[['message','label']].copy(); source='UCI SMS Spam Collection' if p.exists() else 'Synthetic demonstration ONLY (UCI unavailable)';raw=len(f);f=f.dropna();f['message']=f.message.astype(str).str.strip();f=f[f.message!=''];f['group']=f.message.map(lambda x:re.sub(r'[^\w]','',unicodedata.normalize('NFKC',x).casefold()));f=f[f.groupby('group').label.transform('nunique')==1].drop_duplicates('group').reset_index(drop=True);f.label=f.label.astype(int)
 a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(f,groups=f.group));v,t=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=42).split(f.iloc[b],groups=f.iloc[b].group));tr,va,te=f.iloc[a],f.iloc[b[v]],f.iloc[b[t]];x=tr.message.tolist();y=tr.label.tolist();ax=x.copy();ay=y.copy()
 for m,l in zip(x,y):ax.extend(variations(m));ay.extend([l]*4)
 # Supplemental multilingual examples only when UCI is the main benchmark.
 if p.exists():ax+=s.message.tolist();ay+=s.label.tolist()
 models={};metrics={}; logs=[]; tests=te.message.tolist();truth=te.label.tolist()
 def measure(model,xx):
  ts=[]; preds=[]
  for msg in xx:
   start=time.perf_counter();preds.append(int(model.predict([msg])[0]));ts.append((time.perf_counter()-start)*1000)
  r=classification_report(truth,preds,labels=[0,1],output_dict=True,zero_division=0);cm=confusion_matrix(truth,preds,labels=[0,1]).tolist();tn,fp=cm[0];fn,tp=cm[1];return {'accuracy':accuracy_score(truth,preds),'precision':r['1']['precision'],'recall':r['1']['recall'],'f1':r['1']['f1-score'],'ham_f1':r['0']['f1-score'],'matrix':cm,'fpr':fp/max(1,fp+tn),'fnr':fn/max(1,fn+tp),'latency_mean':float(np.mean(ts)),'latency_median':float(np.median(ts)),'latency_p95':float(np.percentile(ts,95)),'samples':len(xx)}
 for name,char,xx,yy in [('Baseline',False,x,y),('Stronger',True,x,y),('Hardened',True,ax,ay)]:
  m=pipe(char);m.fit(xx,yy);models[name]=m;joblib.dump(m,D/(name.lower()+'_model.joblib'));clean=measure(m,tests); result=[]
  for i,cat in enumerate(CATS):
   q=measure(m,[variations(t)[i] if l else t for t,l in zip(tests,truth)]);q['category']=cat;q['drop_pp']=(clean['recall']-q['recall'])*100;result.append(q);logs.append({'model':name,'source':source,**q})
  metrics[name]={'clean':clean,'modified':result,'mean_modified_recall':float(np.mean([q['recall'] for q in result]))}
 cat=Pipeline([('features',TfidfVectorizer(analyzer='char',ngram_range=(2,5))),('clf',LogisticRegression(max_iter=500))]);cat.fit(s.message,s.category);joblib.dump(cat,D/'category.joblib')
 report={'source':source,'raw':raw,'unique':len(f),'synthetic':len(s),'split':{k:{'total':len(z),'spam':int(z.label.sum())} for k,z in [('train',tr),('validation',va),('test',te)]},'metrics':metrics,'timestamp':time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()),'version':'1.0-demo','sha256':hashlib.sha256(f.to_csv(index=False).encode()).hexdigest(),'ieee':'Awaiting licensed import','categories':s.category.value_counts().to_dict()};(D/'report.json').write_text(json.dumps(report,indent=2));pd.DataFrame(logs).to_csv(D/'grinch_log.csv',index=False);pd.concat([z.assign(split=k) for k,z in [('train',tr),('validation',va),('test',te)]]).to_csv(D/'splits.csv',index=False);return report
if __name__=='__main__':
 import sys
 if '--download' in sys.argv:
  try:acquire()
  except Exception as e:print('UCI unavailable:',e)
 print(train()['source'])
