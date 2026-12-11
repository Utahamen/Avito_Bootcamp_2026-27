import os,time,json,argparse,gc
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import pandas as pd,numpy as np
from catboost import CatBoostRegressor,CatBoostClassifier,CatBoostRanker,Pool
from lightgbm import LGBMRegressor,LGBMClassifier,LGBMRanker
from xgboost import XGBRanker
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
F=['pctr','price','item_age_days','category','location_id','user_known','user_history_present','user_views_7d','user_item_views_7d','user_logcat_views_7d','user_item_hours_since_view','user_logcat_view_share_7d','user_logcat_hours_since_view','user_logcat_median_view_price_7d','price_vs_user_logcat_median_7d'];C=['category','location_id']
def groups(d):return d.groupby('search_id',sort=False).size().to_numpy()
def xgb_categories(train, valid, *, legacy=False):
 # Only replay the historical transductive mapping on explicit request.
 cats=pd.Index(train.unique())
 cats=cats.union(pd.Index(valid.unique())) if legacy else cats.sort_values()
 return pd.Categorical(train,categories=cats),pd.Categorical(valid,categories=cats)
class Metric:
 def __init__(self,d):
  keys=pd.MultiIndex.from_frame(d[['search_id','item_id']])
  if not keys.is_monotonic_increasing or not keys.is_unique:
   raise ValueError('Benchmark expects unique rows sorted by search_id, item_id')
  self.y=d.target.to_numpy();self.counts=groups(d);self.n=len(self.counts);self.g=np.repeat(np.arange(self.n),self.counts);self.order=np.arange(len(d));self.rank=self.order-np.repeat(np.r_[0,np.cumsum(self.counts)[:-1]],self.counts);self.ideal=self.dcg(-self.y.astype(float));self.pos=self.ideal>0;self.contact=np.bincount(self.g,weights=self.y==3,minlength=self.n)>0
 def dcg(self,neg):
  idx=np.lexsort((self.order,neg,self.g));top=self.rank<10;return np.bincount(self.g[idx[top]],weights=self.y[idx[top]]/np.log2(self.rank[top]+2),minlength=self.n)
 def calc(self,s):
  if np.shape(s)!=self.y.shape or not np.isfinite(s).all():raise ValueError('Invalid predictions')
  if not self.pos.any():raise ValueError('No searches with an action')
  n=np.divide(self.dcg(-np.asarray(s,dtype=float)),self.ideal,out=np.zeros(self.n),where=self.pos)
  def avg(mask):return float(n[mask].mean()) if mask.any() else None
  return dict(ndcg=avg(self.pos),contact_ndcg=avg(self.contact),no_contact_ndcg=avg(self.pos&~self.contact))
def main(argv=None, *, observe=None, replay_legacy_xgb=False):
 p=argparse.ArgumentParser();p.add_argument('--train',required=True);p.add_argument('--out',required=True);p.add_argument('--fraction',type=float,default=.3);p.add_argument('--iterations',type=int,default=80);p.add_argument('--threads',type=int,default=4);a=p.parse_args(argv)
 out=[];dtype={c:'Int32' if c in C else 'float32' for c in F};dtype.update(search_id='string',item_id='string',day='int8',target='int8')
 for c in pd.read_csv(a.train,usecols=['search_id','item_id','day','target']+F,dtype=dtype,chunksize=200000):
  h=pd.util.hash_pandas_object(c.search_id,index=False).to_numpy();m=((c.day<=2)&(h%10000<int(a.fraction*10000)))|(c.day==4);out.append(c.loc[m].copy())
 d=pd.concat(out,ignore_index=True);del out;tr=d[d.day<=2].sort_values(['search_id','item_id']).reset_index(drop=True);va=d[d.day==4].sort_values(['search_id','item_id']).reset_index(drop=True);del d;gc.collect()
 gt,gv=groups(tr),groups(va);m=Metric(va);y=tr.target.to_numpy();X=tr[F].copy();V=va[F].copy()
 data={'settings':vars(a),'features':F,'train':{'rows':len(tr),'groups':len(gt),'counts':tr.target.value_counts().sort_index().to_dict()},'val':{'rows':len(va),'groups':len(gv),'counts':va.target.value_counts().sort_index().to_dict(),'positive_groups':int(m.pos.sum()),'contact_groups':int(m.contact.sum())},'results':[]}
 print(data,flush=True)
 def run(name,fn):
  print('START',name,flush=True);start=time.perf_counter()
  try:
   s,sec=fn();res=dict(model=name,fit_seconds=sec,total_seconds=time.perf_counter()-start,**m.calc(s))
  except Exception as e:res=dict(model=name,error=str(e))
  data['results'].append(res)
  with open(a.out,'w') as stream:json.dump(data,stream,indent=2)
  print(res,flush=True)
  if observe is not None:observe(res,va,None if 'error' in res else s)
  gc.collect()
 def pred(model,x=X,v=V,target=y,kw=None,prob=False):
  t=time.perf_counter();model.fit(x,target,**(kw or {}));sec=time.perf_counter()-t;return (model.predict_proba(v) @ np.asarray([0,1,3]) if prob else model.predict(v)),sec
 run('pctr',lambda:(V.pctr.to_numpy(),0.));run('constant',lambda:(np.zeros(len(V)),0.))
 lgb=dict(n_estimators=a.iterations,learning_rate=.1,num_leaves=31,n_jobs=a.threads,random_state=42,verbosity=-1);LX=X.copy();LV=V.copy()
 for z in [LX,LV]:
  for c in C:z[c]=z[c].fillna(-1).astype('int32')
 lk={'categorical_feature':C}
 run('LightGBM regression',lambda:pred(LGBMRegressor(**lgb),LX,LV,kw=lk))
 run('LightGBM LambdaRank',lambda:pred(LGBMRanker(**lgb,objective='lambdarank',label_gain=[0,1,2,3],lambdarank_truncation_level=13),LX,LV,kw={**lk,'group':gt}))
 run('LightGBM multiclass',lambda:pred(LGBMClassifier(**lgb),LX,LV,kw=lk,prob=True))
 run('LightGBM RankXENDCG',lambda:pred(LGBMRanker(**lgb,objective='rank_xendcg'),LX,LV,target=np.where(y==3,2,y),kw={**lk,'group':gt}))
 cb=dict(iterations=a.iterations,depth=6,learning_rate=.1,thread_count=a.threads,random_seed=42,verbose=False,allow_writing_files=False);CX=X.copy();CV=V.copy()
 for z in [CX,CV]:
  for c in C:z[c]=z[c].fillna(-1).astype('int32').astype(str)
 run('CatBoost regression',lambda:pred(CatBoostRegressor(**cb),CX,CV,kw={'cat_features':C}))
 run('CatBoost multiclass',lambda:pred(CatBoostClassifier(**cb,loss_function='MultiClass'),CX,CV,kw={'cat_features':C},prob=True))
 def cbr():
  t=time.perf_counter();model=CatBoostRanker(**cb,loss_function='YetiRank');model.fit(Pool(CX,y,group_id=np.repeat(np.arange(len(gt)),gt),cat_features=C));sec=time.perf_counter()-t;return model.predict(CV),sec
 run('CatBoost YetiRank',cbr)
 def xgbr(legacy=False):
  xx=LX.copy();vv=LV.copy()
  for c in C:
   xx[c],vv[c]=xgb_categories(xx[c],vv[c],legacy=legacy)
  return pred(XGBRanker(n_estimators=a.iterations,max_depth=6,learning_rate=.1,tree_method='hist',enable_categorical=True,n_jobs=a.threads,random_state=42,objective='rank:ndcg',ndcg_exp_gain=False,lambdarank_pair_method='topk',lambdarank_num_pair_per_sample=10),xx,vv,kw={'group':gt})
 if replay_legacy_xgb:run('XGBoost rank:ndcg',lambda:xgbr(legacy=True))
 run('XGBoost rank:ndcg (train-only)',xgbr)
 def logistic():
  x=X.copy();v=V.copy()
  for z in [x,v]:
   for c in ['price','item_age_days','user_views_7d','user_item_views_7d','user_logcat_views_7d','user_item_hours_since_view','user_logcat_hours_since_view','user_logcat_median_view_price_7d']:z[c]=np.log1p(z[c].clip(lower=0))
  prep=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler()),[c for c in F if c not in C]),('cat',make_pipeline(SimpleImputer(strategy='constant',fill_value=-1),OneHotEncoder(handle_unknown='ignore')),C)])
  return pred(make_pipeline(prep,LogisticRegression(max_iter=70,C=1,random_state=42)),x,v,prob=True)
 run('LogisticRegression multiclass',logistic)
if __name__=='__main__':main()
