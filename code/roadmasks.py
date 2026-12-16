import json, pickle, numpy as np, rasterio, shapely, os
from rasterio.features import rasterize
from shapely import wkb, box
D='/home/user/work/s1f'
chips=json.load(open(f'{D}/chips.json'))
G=[];C=[];I=[]
for p in ['roads_USA.pkl','roads_rest.pkl']:
    dd=pickle.load(open(f'{D}/{p}','rb'))
    if 'geometry' not in dd: dd={k:sum((v[k] for v in dd.values()),[]) for k in ['geometry','class','id']}
    G+= [wkb.loads(g) for g in dd['geometry']]; C+=list(dd['class']); I+=list(dd['id'])
G=np.array(G,dtype=object); C=np.array(C,dtype=object).astype(str); I=np.array(I,dtype=object)
tree=shapely.STRtree(G)
os.makedirs(f'{D}/roadmask',exist_ok=True)
meta={}
for c in chips:
    name=c['name'].replace('_LabelHand.tif','')
    with rasterio.open(f'{D}/data/LabelHand/{c["name"]}') as r: tr=r.transform; shp=(r.height,r.width)
    bb=box(*c['bounds']); idx=tree.query(bb, predicate='intersects')
    seg=np.zeros(shp,np.int32)
    if len(idx):
        # longer (major) roads drawn last so they win overlaps
        order={'motorway':9,'trunk':8,'primary':7,'secondary':6,'tertiary':5,'residential':3,'unclassified':3,'service':2}
        idx=sorted(idx,key=lambda k:order.get(C[k],1))
        shapes=[(G[k].intersection(bb),n+1) for n,k in enumerate(idx)]
        shapes=[(g,v) for g,v in shapes if not g.is_empty]
        if shapes: seg=rasterize(shapes,out_shape=shp,transform=tr,all_touched=True,fill=0,dtype='int32')
    np.savez_compressed(f'{D}/roadmask/{name}.npz',seg=seg)
    meta[name]={'cls':[C[k] for k in idx],'id':[str(I[k]) for k in idx]}
json.dump(meta,open(f'{D}/roadmask/meta.json','w'))
print('done',len(meta))
