import json, sys, time, s3fs, pyarrow.dataset as ds, pyarrow.compute as pc, collections, pickle, functools, operator
chips=json.load(open('s1f/chips.json'))
ev=collections.defaultdict(list)
for c in chips: ev[c['name'].split('_')[0]].append(c['bounds'])
fs=s3fs.S3FileSystem(anon=True, client_kwargs={'region_name':'us-west-2'})
d=ds.dataset('overturemaps-us-west-2/release/2026-11-18.0/theme=transportation/type=segment/', filesystem=fs, format='parquet')
# per-chip bbox filters (tighter than event union) OR'ed
fl=[]
for e,bs in ev.items():
    if e=='USA': continue
    for b in bs:
        fl.append((pc.field('bbox','xmax')>=b[0])&(pc.field('bbox','xmin')<=b[2])&(pc.field('bbox','ymax')>=b[1])&(pc.field('bbox','ymin')<=b[3]))
flt=functools.reduce(operator.or_, fl)&(pc.field('subtype')=='road')
t=time.time(); tb=d.to_table(filter=flt, columns=['id','geometry','class','bbox'])
print('segments',tb.num_rows, round(time.time()-t),'s')
pickle.dump(tb.to_pydict(), open('s1f/roads_rest.pkl','wb'))
