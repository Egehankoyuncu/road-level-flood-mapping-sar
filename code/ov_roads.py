import json, sys, time, s3fs, pyarrow.dataset as ds, pyarrow.compute as pc, collections, pickle
chips=json.load(open('s1f/chips.json'))
ev=collections.defaultdict(list)
for c in chips: ev[c['name'].split('_')[0]].append(c['bounds'])
fs=s3fs.S3FileSystem(anon=True, client_kwargs={'region_name':'us-west-2'})
d=ds.dataset('overturemaps-us-west-2/release/2026-11-18.0/theme=transportation/type=segment/', filesystem=fs, format='parquet')
print('files',len(d.files)); sys.stdout.flush()
out={}
for e,bs in ev.items():
    if len(sys.argv)>1 and e not in sys.argv[1:]: continue
    x0=min(b[0] for b in bs);y0=min(b[1] for b in bs);x1=max(b[2] for b in bs);y1=max(b[3] for b in bs)
    t=time.time()
    flt=(pc.field('bbox','xmax')>=x0)&(pc.field('bbox','xmin')<=x1)&(pc.field('bbox','ymax')>=y0)&(pc.field('bbox','ymin')<=y1)&(pc.field('subtype')=='road')
    tb=d.to_table(filter=flt, columns=['id','geometry','class','bbox'])
    out[e]=tb; print(e, (round(x0,2),round(y0,2),round(x1,2),round(y1,2)), 'segments',tb.num_rows, round(time.time()-t),'s'); sys.stdout.flush()
pickle.dump({k:v.to_pydict() for k,v in out.items()}, open('s1f/roads_%s.pkl'%('_'.join(sys.argv[1:]) or 'all'),'wb'))
