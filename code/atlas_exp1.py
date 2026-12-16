import sys, json, numpy as np, pandas as pd, lightgbm as lgb, time, os
sys.path.insert(0,'/home/user/scripts'); import atlas_feats as A
D='/home/user/work/s1f'; OUT='/home/user/work/atlas_exp1'; os.makedirs(OUT,exist_ok=True)
meta=json.load(open(f'{D}/roadmask/meta.json'))
names=sorted(meta); ev=np.array([n.split('_')[0] for n in names])
rng=np.random.default_rng(0)
print('loading',flush=True); t0=time.time()
SAMP={}
class _L:
    def __getitem__(self,n): return A.load(n)
DATA=_L()
for n in names:
    F1,F2,lab,_,_=A.load(n)
    ok=np.where((lab>=0)&np.isfinite(F1[:,:3]).all(1)&np.isfinite(F2).all(1))[0]
    if len(ok): s=rng.choice(ok,min(3000,len(ok)),replace=False); SAMP[n]=(F1[s],F2[s],lab[s])
print('sampled',round(time.time()-t0),flush=True)
def sample(nm):
    nm=[n for n in nm if n in SAMP]
    return tuple(np.concatenate([SAMP[n][i] for n in nm]) for i in range(3))
P=dict(objective='binary',learning_rate=0.05,num_leaves=63,min_data_in_leaf=100,feature_fraction=0.9,bagging_fraction=0.8,bagging_freq=1,verbose=-1,num_threads=3,seed=0)
def fit(X,y): return lgb.train(P,lgb.Dataset(X,y),num_boost_round=300)
def predict(m,n,which):
    F1,F2,lab,otsu,seg=DATA[n]
    CACHE[n]=(lab,seg)
    X=F1 if which=='s1' else np.concatenate([F1,F2],1)
    p=m.predict(X,num_threads=3)
    bad=~np.isfinite(X[:,:3]).all(1)
    return (p>0.5).astype(np.int8), bad
rows=[]
CACHE={}
def score(n,pred,model,split,fold):
    lab,seg=CACHE[n]
    v=lab>=0
    r=dict(chip=n,event=n.split('_')[0],model=model,split=split,fold=fold)
    for tag,m in [('all',v),('road',v&(seg>0))]:
        y=lab[m]==1; p=pred[m]==1
        r[f'{tag}_tp']=int((y&p).sum()); r[f'{tag}_fp']=int((~y&p).sum()); r[f'{tag}_fn']=int((y&~p).sum()); r[f'{tag}_tn']=int((~y&~p).sum())
    # segment level: flooded if >=20% of its labeled pixels in chip are water
    ids=seg[v]; yy=lab[v]==1; pp=pred[v]==1
    k=ids>0
    if k.any():
        df=pd.DataFrame(dict(s=ids[k],y=yy[k],p=pp[k])).groupby('s').agg(n=('y','size'),y=('y','mean'),p=('p','mean'))
        df=df[df.n>=5]
        Y=df.y>=0.2; Pp=df.p>=0.2
        r.update(seg_n=len(df),seg_tp=int((Y&Pp).sum()),seg_fp=int((~Y&Pp).sum()),seg_fn=int((Y&~Pp).sum()),seg_tn=int((~Y&~Pp).sum()))
    rows.append(r)
# Otsu baseline (provided with dataset)
for n in names:
    d=DATA[n]; CACHE[n]=(d[2],d[4]); o=d[3].astype(np.int8); score(n,(o==1).astype(np.int8),'otsu_s1','none','-')
# official split
spl=lambda f:[l.split(',')[0].replace('_S1Hand.tif','') for l in open(f'{D}/data/splits/flood_handlabeled/{f}').read().split()]
tr=spl('flood_train_data.csv')+spl('flood_valid_data.csv'); te=spl('flood_test_data.csv')
for which in ['s1','s1s2']:
    X1,X2,y=sample(tr); X=X1 if which=='s1' else np.concatenate([X1,X2],1)
    m=fit(X,y)
    for n in te:
        pr,_=predict(m,n,which); score(n,pr,'lgbm_'+which,'official','test')
    print('official',which,round(time.time()-t0),flush=True)
# leave-one-event-out
for e in sorted(set(ev)):
    trn=[n for n in names if not n.startswith(e+'_')]; tst=[n for n in names if n.startswith(e+'_')]
    X1,X2,y=sample(trn)
    for which in ['s1','s1s2']:
        X=X1 if which=='s1' else np.concatenate([X1,X2],1)
        m=fit(X,y)
        for n in tst:
            pr,_=predict(m,n,which); score(n,pr,'lgbm_'+which,'loeo',e)
    print('loeo',e,round(time.time()-t0),flush=True)
pd.DataFrame(rows).to_csv(f'{OUT}/chip_scores.csv',index=False)
print('done',round(time.time()-t0))
