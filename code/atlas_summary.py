import pandas as pd, numpy as np
D='/home/user/work/atlas_exp1'; S=pd.read_csv(f'{D}/chip_scores.csv')
spl=lambda f:[l.split(',')[0].replace('_S1Hand.tif','') for l in open(f'/home/user/work/s1f/data/splits/flood_handlabeled/{f}').read().split()]
te=set(spl('flood_test_data.csv'))
def agg(d):
    r={}
    for t in ['all','road']:
        tp,fp,fn=d[f'{t}_tp'].sum(),d[f'{t}_fp'].sum(),d[f'{t}_fn'].sum()
        r[f'{t}_IoU']=tp/(tp+fp+fn); r[f'{t}_recall']=tp/(tp+fn); r[f'{t}_prec']=tp/(tp+fp)
    tp,fp,fn=d.seg_tp.sum(),d.seg_fp.sum(),d.seg_fn.sum()
    r['seg_F1']=2*tp/(2*tp+fp+fn); r['seg_recall']=tp/(tp+fn); r['seg_flooded']=int(tp+fn); r['seg_n']=int(d.seg_n.sum()); r['chips']=len(d)
    return pd.Series(r)
S['in_test']=S.chip.isin(te)
rows=[]
for (m,s),d in S.groupby(['model','split']):
    rows.append(dict(model=m,split=s,subset='all chips',**agg(d)))
    rows.append(dict(model=m,split=s,subset='official test chips',**agg(d[d.in_test])))
A=pd.DataFrame(rows); A=A[~((A.split=='official')&(A.subset=='all chips'))]
pd.set_option('display.width',250)
print(A.round(3).to_string())
E=S[S.split.isin(['loeo','none'])].groupby(['model','event']).apply(agg).reset_index()
print(E.pivot(index='event',columns='model',values=['all_IoU','road_IoU','seg_recall']).round(2).to_string())
A.to_csv(f'{D}/summary.csv',index=False); E.to_csv(f'{D}/by_event.csv',index=False)
