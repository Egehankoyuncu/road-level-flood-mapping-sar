import numpy as np, pandas as pd, json, glob, os, rasterio
D='/home/user/work/s1f'; O='/home/user/work/atlas_exp2'
spl=lambda f:[l.split(',')[0].replace('_S1Hand.tif','') for l in open(f'{D}/data/splits/flood_handlabeled/{f}').read().split()]
te=set(spl('flood_test_data.csv'))
rows=[]
for f in sorted(glob.glob(f'{O}/pred_*.npz')):
    fold=os.path.basename(f)[5:-4]; P=np.load(f)
    for n in P.files:
        with rasterio.open(f'{D}/data/LabelHand/{n}_LabelHand.tif') as r: lab=r.read(1).ravel()
        seg=np.load(f'{D}/roadmask/{n}.npz')['seg'].ravel(); pred=P[n].ravel()
        v=lab>=0; r=dict(chip=n,event=n.split('_')[0],model='unet_s1',split='official' if fold=='official' else 'group4',fold=fold)
        for tag,m in [('all',v),('road',v&(seg>0))]:
            y=lab[m]==1; p=pred[m]==1
            r[f'{tag}_tp']=int((y&p).sum()); r[f'{tag}_fp']=int((~y&p).sum()); r[f'{tag}_fn']=int((y&~p).sum())
        ids=seg[v]; k=ids>0
        df=pd.DataFrame(dict(s=ids[k],y=lab[v][k]==1,p=pred[v][k]==1)).groupby('s').agg(n=('y','size'),y=('y','mean'),p=('p','mean')); df=df[df.n>=5]
        Y=df.y>=0.2; Pp=df.p>=0.2
        r.update(seg_n=len(df),seg_tp=int((Y&Pp).sum()),seg_fp=int((~Y&Pp).sum()),seg_fn=int((Y&~Pp).sum()))
        rows.append(r)
S=pd.DataFrame(rows); S['in_test']=S.chip.isin(te); S.to_csv(f'{O}/chip_scores_unet.csv',index=False)
def agg(d):
    r={}
    for t in ['all','road']:
        tp,fp,fn=d[f'{t}_tp'].sum(),d[f'{t}_fp'].sum(),d[f'{t}_fn'].sum(); r[f'{t}_IoU']=tp/(tp+fp+fn); r[f'{t}_recall']=tp/(tp+fn)
    tp,fp,fn=d.seg_tp.sum(),d.seg_fp.sum(),d.seg_fn.sum(); r['seg_F1']=2*tp/(2*tp+fp+fn); r['seg_recall']=tp/(tp+fn); r['chips']=len(d)
    return pd.Series(r)
E1=pd.read_csv('/home/user/work/atlas_exp1/chip_scores.csv'); E1['in_test']=E1.chip.isin(te)
A=pd.concat([S,E1[E1.model.isin(['lgbm_s1','otsu_s1'])]])
out=[]
for (m,s),d in A.groupby(['model','split']):
    if s!='official': out.append(dict(model=m,split=s,subset='all chips',**agg(d)))
    out.append(dict(model=m,split=s,subset='official test',**agg(d[d.in_test])))
T=pd.DataFrame(out); T.to_csv(f'{O}/summary_exp2.csv',index=False)
pd.set_option('display.width',250); print(T.round(3).to_string())
ev=A[A.split.isin(['group4','loeo','none'])].groupby(['model','event']).apply(agg).reset_index()
print(ev.pivot(index='event',columns='model',values=['road_IoU','seg_recall']).round(2).to_string()); ev.to_csv(f'{O}/by_event_exp2.csv',index=False)
