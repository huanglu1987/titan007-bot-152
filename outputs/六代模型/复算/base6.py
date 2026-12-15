"""建立同场对照。验证期与检验期使用五代锁定参数；更早资料使用向前分段的拟合。"""
from gather6 import *
import numpy as np
from inputs5 import load, prematch, estimates, annotate31, M
from contrast import roll
from choices import strategies
from guard import mix,extend
from protocol import forecast,verified
from model import LABELS
from profiles import replay
from transfer import rolling
from signals import no_prices
from football import future
import model,context_form
from threadpoolctl import threadpool_limits

VAL='2026-10-01 12:00'
TEST='2026-11-01 12:00'
OUT='2026-12-11 12:00'
LIMIT=prior(TEST)
def recent(rows):
    # 已有完场表覆盖到12月12日上午。对最后两日的目标，任何可用记录至少早开球32小时。
    hist=list(read(D/'补充战绩.gz'))+list(read(HISTORY))
    oldids={r['sid'] for r in hist}
    more=[r for r in read(L/'末两日赛果.gz') if r['sid'] not in oldids and r['at']<=prior(max(v['at'] for v in rows))]
    hist.extend(more)
    hist.sort(key=lambda r:(r['at'],r['sid']))
    index={v[0]:v[1:] for v in read(D/'过往半场与赛历.gz')}
    p=replay(hist,rows,index,len(rows))
    past=[r for r in hist if r['at']>='2023-07-01 10:30']
    res=rolling(past,rows,index)
    del index,oldids
    context_form.LAG_H=model.LAG_H=32
    h0,c0=model.history_features(past,rows),context_form.context_features(past,rows)
    h,c=model.history_features(hist,rows),context_form.context_features(hist,rows)
    del hist,past
    f=no_prices(json.loads((M/'参照战绩.json').read_text()),h0,c0)
    q,a=estimates(json.loads((M/'参照31.json').read_text()),rows,h0,c0,f)
    annotate31(rows,h0,f,q)
    d=prematch(rows,future(h,c,p),(h,c,p),res)
    d.update(baseprob=q,base=np.array([LABELS.index(r['pick']) for r in rows]),sid=np.array([r['sid'] for r in rows]),
             at=np.array([r['at'] for r in rows]),days=np.array([r['batch'] for r in rows]))
    return d
def group(name,spec):
    if name=='早期':
        d=load('开发')
        x,y,p,parts=roll(d,d.pop('target'))
        records=[r for r in read(DATA/'开发入选.gz') if r['at']>='2025-08-01']
        opts=strategies(x,p)
        prob,pick=mix(x,opts)
    elif name=='新期':
        records=list(read(L/'末两日入选.gz'))
        x=recent(records)
        opts=forecast(x,spec)
        prob,pick=mix(x,opts)
    else:
        x,opts=extend(name)
        records=list(read(DATA/(name+'入选.gz')))
        prob,pick=opts['guard']
    assert np.array_equal(x['sid'],[r['sid'] for r in records]) and (x['n']>=5).all()
    assert np.array_equal(x['base'],[LABELS.index(r['pick']) for r in records])
    assert all('hg' not in r and 'ag' not in r for r in records)
    x.update(five=pick,prob=prob,robust=opts['primary'][0],group=np.array([name]*len(pick)))
    print(name,len(records),'最早',min(x['at']),'最晚',max(x['at']),flush=True)
    return records,x
def combine():
    spec=verified()
    if not (L/'末两日入选.gz').exists():pack()
    parts=[group(name,spec) for name in ('早期','原组','追加','存档','新期')]
    keys=set.intersection(*(set(d) for r,d in parts))-{'target'}
    allr=[r for rows,d in parts for r in rows]
    order=np.array(sorted(range(len(allr)),key=lambda i:(allr[i]['at'],allr[i]['sid'])))
    rows=[allr[i] for i in order]
    out={k:np.concatenate([d[k] for r,d in parts])[order] for k in sorted(keys)}
    assert len(set(out['sid']))==len(rows)
    assert np.all(out['sid']==[r['sid'] for r in rows])
    write(L/'统一赛前.gz',rows)
    np.savez_compressed(L/'基础概率.npz',**out)
    # 本文件只生成10月末截止点以前的可训练标签。检验期标签留在评分脚本。
    ix=out['at']<LIMIT
    need=set(out['sid'][ix])
    labels={r['sid']:int(np.sign(r['ag']-r['hg']))+1 for r in read(HISTORY) if r['at']<LIMIT and r['sid'] in need}
    ref=out['sid'][ix]
    np.savez_compressed(L/'训练赛果.npz',sid=ref,y=np.array([labels[sid] for sid in ref]))
    print('总数',len(rows),'可训练',len(ref),'历史时限',LIMIT,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):combine()
