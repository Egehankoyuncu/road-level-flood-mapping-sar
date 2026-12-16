import sys, os, json, time, numpy as np, pandas as pd, rasterio, torch, torch.nn as nn, torch.nn.functional as Fn
torch.set_num_threads(int(os.environ.get('NT','3'))); torch.manual_seed(0); np.random.seed(0)
D='/home/user/work/s1f'; OUT='/home/user/work/atlas_exp2'; os.makedirs(OUT,exist_ok=True)
meta=json.load(open(f'{D}/roadmask/meta.json')); names=sorted(meta)
def load(n):
    with rasterio.open(f'{D}/data/S1Hand/{n}_S1Hand.tif') as r: s1=r.read().astype(np.float32)
    with rasterio.open(f'{D}/data/LabelHand/{n}_LabelHand.tif') as r: lab=r.read(1).astype(np.int8)
    ok=np.isfinite(s1).all(0)
    x=np.where(ok,np.clip((s1-np.array([-12,-19])[:,None,None])/5,-4,4),0).astype(np.float32)
    x=np.concatenate([x,ok[None].astype(np.float32)],0)
    lab=np.where(ok,lab,-1)
    return x,lab
X={};Y={}
for n in names: X[n],Y[n]=load(n)
def block(i,o): return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(inplace=True),nn.Conv2d(o,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(inplace=True))
class UNet(nn.Module):
    def __init__(s,c=3,b=16):
        super().__init__(); ch=[b,2*b,4*b,8*b]
        s.d=nn.ModuleList([block(c,ch[0]),block(ch[0],ch[1]),block(ch[1],ch[2]),block(ch[2],ch[3])])
        s.u=nn.ModuleList([nn.ConvTranspose2d(ch[3],ch[2],2,2),nn.ConvTranspose2d(ch[2],ch[1],2,2),nn.ConvTranspose2d(ch[1],ch[0],2,2)])
        s.ub=nn.ModuleList([block(2*ch[2],ch[2]),block(2*ch[1],ch[1]),block(2*ch[0],ch[0])]); s.o=nn.Conv2d(ch[0],1,1)
    def forward(s,x):
        f=[]
        for i,d in enumerate(s.d):
            x=d(x if i==0 else Fn.max_pool2d(x,2)); f.append(x)
        x=f[-1]
        for u,b,sk in zip(s.u,s.ub,f[-2::-1]): x=b(torch.cat([u(x),sk],1))
        return s.o(x)
def batch(tr,bs=8,cs=256):
    xs=[];ys=[]
    for n in np.random.choice(tr,bs):
        i,j=np.random.randint(0,512-cs+1,2); x=X[n][:,i:i+cs,j:j+cs]; y=Y[n][i:i+cs,j:j+cs]
        if np.random.rand()<.5: x=x[:,:,::-1]; y=y[:,::-1]
        if np.random.rand()<.5: x=x[:,::-1]; y=y[::-1]
        k=np.random.randint(4); x=np.rot90(x,k,(1,2)); y=np.rot90(y,k)
        xs.append(x.copy()); ys.append(y.copy())
    return torch.from_numpy(np.stack(xs)),torch.from_numpy(np.stack(ys)).long()
def lossf(p,y):
    v=(y>=0).float(); t=(y==1).float(); p=p[:,0]
    bce=(Fn.binary_cross_entropy_with_logits(p,t,reduction='none',pos_weight=torch.tensor(2.0))*v).sum()/v.sum().clamp(min=1)
    s=torch.sigmoid(p)*v; dice=1-(2*(s*t).sum()+1)/(s.sum()+(t*v).sum()+1)
    return bce+dice
def train(tr,steps):
    m=UNet(); opt=torch.optim.AdamW(m.parameters(),1e-3,weight_decay=1e-4)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=steps)
    m.train(); t0=time.time()
    for s in range(steps):
        x,y=batch(tr); l=lossf(m(x),y); opt.zero_grad(); l.backward(); opt.step(); sch.step()
        if s%200==0: print('  step',s,round(l.item(),3),round(time.time()-t0),flush=True)
    return m
@torch.no_grad()
def pred(m,n):
    m.eval(); x=torch.from_numpy(X[n][None]); p=torch.sigmoid(m(x))[0,0].numpy()
    p2=torch.sigmoid(m(torch.flip(x,[3])))[0,0].numpy()[:,::-1]
    return ((p+p2)/2>0.5).astype(np.int8)
if __name__=='__main__':
    mode=sys.argv[1]; steps=int(sys.argv[2])
    if mode=='time':
        m=UNet(); t=time.time()
        for _ in range(5):
            x,y=batch(names); l=lossf(m(x),y); l.backward()
        print('s/step',(time.time()-t)/5, sum(p.numel() for p in m.parameters())); sys.exit()
    folds={}
    if mode=='official':
        spl=lambda f:[l.split(',')[0].replace('_S1Hand.tif','') for l in open(f'{D}/data/splits/flood_handlabeled/{f}').read().split()]
        folds['official']=(spl('flood_train_data.csv')+spl('flood_valid_data.csv'),spl('flood_test_data.csv'))
    elif mode=='group4':
        G={'g1':['USA','Sri-Lanka'],'g2':['India','Mekong','Bolivia'],'g3':['Paraguay','Pakistan','Nigeria'],'g4':['Ghana','Spain','Somalia']}
        for g,evs in G.items():
            folds[g]=([n for n in names if n.split('_')[0] not in evs],[n for n in names if n.split('_')[0] in evs])
    else:
        for e in sorted(set(n.split('_')[0] for n in names)):
            folds[e]=([n for n in names if not n.startswith(e+'_')],[n for n in names if n.startswith(e+'_')])
    for f,(tr,te) in folds.items():
        if os.path.exists(f'{OUT}/pred_{f}.npz'): continue
        t0=time.time(); m=train(tr,steps)
        np.savez_compressed(f'{OUT}/pred_{f}.npz',**{n:pred(m,n) for n in te})
        print('fold',f,len(te),round(time.time()-t0),flush=True)
