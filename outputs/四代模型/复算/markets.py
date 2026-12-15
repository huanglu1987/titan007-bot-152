"""统一报价截面，在每个开发窗口和独立检验期前重建3.1，导出纯赛前输入。"""
from collect import *
from history4 import FOLDS,prior
import numpy as np
from signals import can_blend,adequate,build_inputs,anchor_prediction
from upgrade import fit_legacy,backup_models,take
from more_odds import stage
from train import fit
from model import label,quality,market_input,apply_fit
from decisions import annotate
from collections import defaultdict
from threadpoolctl import threadpool_limits
from snapshots import asof
import gzip
M=ROOT/'权重'
RULE=json.loads((BOT/'model.json').read_text())['policy']
def dump(name,data):
    name.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2))
def trim(r):
    r=dict(r)
    r['batch']=batch(r['at'])
    cut=r['batch']+' 12:00'
    if r.get('listed_time') and r['at']!=r['listed_time']:
        r.update(eu={},snapshot={},eu_issue='列示开赛时间偏差')
    r['eu']={k:v for k,v in r.get('eu',{}).items() if v[3] and v[3]<cut}
    r['snapshot']={k:v for k,v in r.get('snapshot',{}).items() if k in r['eu'] and r['eu'][k][3]<=v[3]<cut}
    for k in ('ah','ou'):r.setdefault(k,{})
    return r
def pack(group):
    plan=list(read(D/(group+'清单.gz')))
    if group=='全域':already={r['sid']:r for r in read(D/'独立赛前.gz')}
    else:already={}
    cutoff=prior(FOLDS[-1])
    def get(row):
        if row['sid'] in already:return already[row['sid']]
        r=dict(row)
        for k in ('eu','ah'):
            path=W/'raw'/f"{r['sid']}-{k}.gz"
            if not path.is_file():raise RuntimeError('等待采集 '+str(path))
            a=next(read(path))
            assert a['at']==r['at'] and a['sid']==r['sid']
            if 'issue' in a:r[k+'_issue']=a['issue']
            if a.get('source')=='prior':r['prior']=True
            if 'read' in a:r[k+'_fetch']=a['read']
            for col in (('eu','snapshot','listed_time') if k=='eu' else ('ah','ou','past')):
                if col in a:r[col]=a[col]
        if r.get('prior') and 'snapshot' not in r:
            extra_snapshot(r)
        return trim(r)
    rows=sorted([get(r) for r in plan],key=lambda r:(r['at'],r['sid']))
    if group=='开发':
        assert max(r['at'] for r in rows)<cutoff
    else:
        assert len(rows)==len({r['sid'] for r in rows})==10000 and min(r['at'] for r in rows)>FOLDS[-1]
    assert all('hg' not in r and 'ag' not in r for r in rows)
    write(D/(group+'赛前.gz'),rows)
    print(group,summary(rows),flush=True)
def extra_snapshot(r):
    path=W.parent/'t24/raw'/f"{r['sid']}.js.gz"
    if path.is_file():
        with gzip.open(path,'rb') as f:r['snapshot']=asof(f.read(),r,{'eu':r['eu'],'listed_time':r['at']})
def summary(rows):
    return dict(n=len(rows),eu=sum(bool(r['eu']) for r in rows),ah=sum(bool(r['ah']) for r in rows),
                pair=sum(adequate(r) and can_blend(r) for r in rows),snapshot=sum(len(r['snapshot'])>=3 for r in rows),
                corners=sum(1 for r in rows if len(r.get('past',[]))==2 and all(sum(x[7]>=0 for x in a)>=3 for a in r['past'])),
                issues=dict(Counter(r[k] for r in rows for k in ('eu_issue','ah_issue') if r.get(k))))
def indexes(ids,target):
    order=np.argsort(ids)
    idx=order[np.searchsorted(ids[order],target)]
    assert np.array_equal(ids[idx],target)
    return idx
def f31(rows):
    target=np.array([r['sid'] for r in rows])
    with np.load(W/'base31.npz') as f:
        j=indexes(f['ids'],target)
        k=j+len(f['h'])-len(f['ids'])
        return f['h'][k],f['c'][k],f['form'][j]
def retrain(tr,h,c,f):
    bk=backup_models(tr,h)
    ids=np.array([i for i,r in enumerate(tr) if can_blend(r)])
    rows=[tr[i] for i in ids]
    z=build_inputs(rows,h[ids],c[ids],f[ids])
    prev=np.array([stage(r)=='v2' for r in rows])
    y=np.array([label(r) for r in rows])
    return dict(back=bk,anchor=fit_legacy(take(z,prev),y[prev]),both=fit(z['old'],y,.6*len(y),z['offset']),
                asian=fit(z['shape'],y,.35*len(y),z['ahprior']),train=len(tr),until=max(r['at'] for r in tr))
def estimates(spec,rows,h,c,f):
    p=f.copy(); asia=f.copy()
    for tag in ('both','old','eu','ah'):
        j=[i for i,r in enumerate(rows) if ('both' if can_blend(r) else 'old' if r['eu'] and r['ah'] else 'eu' if r['eu'] else 'ah' if r['ah'] else 'none')==tag]
        if not j:continue
        part=[rows[i] for i in j]
        if tag=='both':
            for start in range(0,len(j),550):
                ix=j[start:start+550]
                z=build_inputs(part[start:start+550],h[ix],c[ix],f[ix])
                p[ix]=anchor_prediction(spec['anchor'],z)
                asia[ix]=apply_fit(spec['asian'],z['shape'],z['ahprior'])
        elif tag=='old':
            p[j]=apply_fit(spec['both'],*market_input('both',part,h[j]))
            asia[j]=apply_fit(spec['back']['ah'],*market_input('ah',part,h[j]))
        else:
            p[j]=apply_fit(spec['back'][tag],*market_input(tag,part,h[j]))
            if tag=='ah':asia[j]=p[j]
    return p,asia
def build_dev(offline=False):
    source=[r for r in read(MARKET) if r['at']<prior(FOLDS[-1])]
    for r in source:
        if not offline and r['at']>=FOLDS[2]:extra_snapshot(r)
    source=list(map(trim,source))
    # 与历史回测同样分期，切去正午之后或缺少可核实发布时间的欧赔。
    inputs=[{k:v for k,v in r.items() if k not in ('ag','hg')} for r in source if r['at']>=FOLDS[2]]
    for r in inputs:r['legacy']=True
    inputs+=list(read(D/'开发赛前.gz'))
    inputs.sort(key=lambda r:(r['at'],r['sid']))
    assert len({r['sid'] for r in inputs})==len(inputs)
    if offline:inputs=list(read(D/'开发合并.gz'))
    else:write(D/'开发合并.gz',inputs)
    print('合并开发',summary(inputs),flush=True)
    h,c,f=f31(source+inputs)
    p=[];a=[];report=[]
    for left,right in zip(FOLDS[2:],FOLDS[3:]+['9999']):
        tr=[j for j,r in enumerate(source) if r['at']<prior(left)]
        ev=[j for j,r in enumerate(inputs) if left<=r['at']<right]
        spec=retrain([source[k] for k in tr],h[tr],c[tr],f[tr])
        report.append({'开始':left,'样本':len(tr),'最后':spec['until'],'开发预测':len(ev)})
        print(report[-1],flush=True)
        if ev:
            record=[inputs[k] for k in ev]
            ix=np.array(ev)+len(source)
            pp,aa=estimates(spec,record,h[ix],c[ix],f[ix])
            p.append(pp);a.append(aa)
        else:
            dump(M/'参照31.json',spec)
    dump(M/'初盘分期.json',report)
    emit('开发',inputs,h[len(source):],f[len(source):],np.vstack(p),np.vstack(a))
def baseline(group):
    rows=list(read(D/(group+'赛前.gz')))
    h,c,f=f31(rows)
    spec=json.loads((M/'参照31.json').read_text())
    p,a=estimates(spec,rows,h,c,f)
    emit(group,rows,h,f,p,a)
def annotate31(rows,h,f,p):
    batches=defaultdict(list)
    for i,r in enumerate(rows):
        r.update(samples=int(h[i,13]),quality=quality(r,h[i]),probs=p[i].tolist(),form_probs=f[i].tolist())
        batches[r['batch']].append(r)
    for sub in batches.values():annotate(sub,RULE)
def emit(group,rows,h,f,p,asia):
    annotate31(rows,h,f,p)
    for r,a in zip(rows,asia):
        r['asia']=a.tolist()
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
    print(group,len(rows),Counter(r['quality'] for r in rows),flush=True)
    write(D/(group+'参照.gz'),rows)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        offline='--offline' in sys.argv
        for group in [v for v in sys.argv[1:] if v!='--offline']:
            if not offline:pack(group)
            if group=='开发':build_dev(offline)
            else:baseline(group)
