import numpy as np, rasterio, os, json
from scipy.ndimage import uniform_filter
D='/home/user/work/s1f'
def nanmean_filter(x,k):
    m=np.isfinite(x); xx=np.where(m,x,0)
    s=uniform_filter(xx,k,mode='nearest'); n=uniform_filter(m.astype(float),k,mode='nearest')
    with np.errstate(invalid='ignore',divide='ignore'): return s/n
def load(name):
    with rasterio.open(f'{D}/data/S1Hand/{name}_S1Hand.tif') as r: s1=r.read().astype(np.float32)
    with rasterio.open(f'{D}/data/S2Hand/{name}_S2Hand.tif') as r: s2=r.read().astype(np.float32)
    with rasterio.open(f'{D}/data/LabelHand/{name}_LabelHand.tif') as r: lab=r.read(1)
    with rasterio.open(f'{D}/data/S1OtsuLabelHand/{name}_S1OtsuLabelHand.tif') as r: otsu=r.read(1)
    seg=np.load(f'{D}/roadmask/{name}.npz')['seg']
    vv,vh=s1[0],s1[1]
    s1f=[vv,vh,vv-vh]
    for k in (5,15):
        s1f+= [nanmean_filter(vv,k),nanmean_filter(vh,k)]
    s2=s2/10000.0
    g,nir,sw=s2[2],s2[7],s2[11]
    with np.errstate(invalid='ignore',divide='ignore'):
        ndwi=(g-nir)/(g+nir); mndwi=(g-sw)/(g+sw)
    s2f=list(s2)+[ndwi,mndwi]
    F1=np.stack(s1f,-1).reshape(-1,len(s1f)); F2=np.stack(s2f,-1).reshape(-1,len(s2f))
    return F1,F2,lab.ravel(),otsu.ravel(),seg.ravel()
S1NAMES=['VV','VH','VVminusVH','VV_m5','VH_m5','VV_m15','VH_m15']
