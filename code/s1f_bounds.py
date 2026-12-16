import json, rasterio, numpy as np, sys, os
from rasterio.warp import transform_bounds
from concurrent.futures import ThreadPoolExecutor
os.environ['GDAL_DISABLE_READDIR_ON_OPEN']='EMPTY_DIR'
names=json.load(open(sys.argv[1]))
def f(n):
    try:
        with rasterio.open('/vsicurl/https://storage.googleapis.com/sen1floods11/'+n) as r:
            a=r.read(1); b=transform_bounds(r.crs,'EPSG:4326',*r.bounds)
            return dict(name=n.split('/')[-1], bounds=b, flood=int((a==1).sum()), valid=int((a>=0).sum()), shape=a.shape, res=r.res)
    except Exception as e: return dict(name=n, err=repr(e)[:120])
with ThreadPoolExecutor(16) as ex: out=list(ex.map(f,names))
json.dump(out,open(sys.argv[2],'w'))
ok=[o for o in out if 'err' not in o]; print(len(ok),'ok', len(out)-len(ok),'err'); print(ok[0])
