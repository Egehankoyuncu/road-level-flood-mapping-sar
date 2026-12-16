import json, pickle, sys, numpy as np, rasterio, shapely, os
from rasterio.features import rasterize
from shapely import wkb, box
os.environ['GDAL_DISABLE_READDIR_ON_OPEN']='EMPTY_DIR'
chips=json.load(open('s1f/chips.json'))
R={}
for p in sys.argv[2:]:
    dd=pickle.load(open(p,'rb'))
    if 'geometry' not in dd: dd={k:sum((v[k] for v in dd.values()),[]) for k in ['geometry','class']}
    geoms=[wkb.loads(g) for g in dd['geometry']]
    R.setdefault('g',[]).extend(geoms); R.setdefault('c',[]).extend(dd['class'])
G=np.array(R['g'],dtype=object); C=np.array(R['c'],dtype=object)
tree=shapely.STRtree(G)
rows=[]
for c in chips:
    if sys.argv[1]!='all' and not c['name'].startswith(sys.argv[1]): continue
    bb=box(*c['bounds']); idx=tree.query(bb, predicate='intersects')
    if len(idx)==0:
        rows.append(dict(name=c['name'],n_seg=0,road_px=0,road_flood_px=0,road_dry_px=0)); continue
    with rasterio.open('/vsicurl/https://storage.googleapis.com/sen1floods11/v1.1/data/flood_events/HandLabeled/LabelHand/'+c['name']) as r:
        lab=r.read(1); tr=r.transform; crs=r.crs
    gs=[g.intersection(bb) for g in G[idx]]
    m=rasterize([(g,1) for g in gs if not g.is_empty], out_shape=lab.shape, transform=tr, all_touched=True, fill=0, dtype='uint8')
    rows.append(dict(name=c['name'],n_seg=len(idx),road_px=int((m==1).sum()),road_flood_px=int(((m==1)&(lab==1)).sum()),road_dry_px=int(((m==1)&(lab==0)).sum()), classes=dict(zip(*np.unique(C[idx].astype(str),return_counts=True)))))
json.dump(rows,open('s1f/roadstats_%s.json'%sys.argv[1],'w'),default=int)
n=len(rows); w=[r for r in rows if r['road_px']>0]; f=[r for r in rows if r['road_flood_px']>0]
print(sys.argv[1],'chips',n,'with road',len(w),'with flooded road px',len(f),'sum road px',sum(r['road_px'] for r in rows),'flooded road px',sum(r['road_flood_px'] for r in rows))
