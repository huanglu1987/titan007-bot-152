"""冻结赛程清单，单独保存赛前输入。只读球探公开的初盘和过去的完场页。"""
from pathlib import Path
from datetime import datetime,timedelta,date
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import re,sys,json,hashlib,time,threading,os
import httpx
ROOT=Path(__file__).resolve().parents[1]
BOT=ROOT.parent/'球探胜平负'
D=ROOT/'数据'
W=ROOT.parents[1]/'work/v4'
OLD=ROOT.parent/'低赔分档回测/复算'
sys.path.insert(0,str(BOT))
from snapshots import previous,asof
from dataset import MARKET,HISTORY,read,write
from titan import EU_URL,AS_URL,eu_open,asian_open,ZONE,_headers
def batch(at):
    return (datetime.fromisoformat(at)-timedelta(hours=12)).date().isoformat()
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def plan():
    exclude={r['sid'] for src in (MARKET,BOT/'平局专项/新增盘口.jsonl.gz',OLD/'全赛程初盘.jsonl.gz',OLD/'新增初盘.jsonl.gz',W.parent/'bands/selected.gz') for r in read(src)}
    for dd in ['draw31/fresh','prices','bands/raw','runtime/odds']:
        for p in (W.parent/dd).glob('*.gz'):
            if p.name[:1].isdigit():exclude.add(int(re.match('[0-9]+',p.name)[0]))
    def key(r):
        return hashlib.sha256(('noon-v4-20261213|'+str(r['sid'])).encode()).digest()
    rows=[{k:v for k,v in r.items() if k not in ('hg','ag')} for r in read(HISTORY) if '2025-08-01 12:00'<=r['at']<'2026-12-11 12:00']
    a=sorted([r for r in rows if r['at']>='2026-10-01 12:00'],key=key)
    fresh=[r for r in a if r['sid'] not in exclude]
    dev=sorted([r for r in rows if r['at']<'2026-09-29' and r['sid'] not in exclude],key=key)[:1500]
    test=fresh[:10000]
    assert len(test)==10000 and len(dev)==1500 and len(set(r['sid'] for r in test+dev))==11500
    # 主样本排除既有盘口研究，另取不排除的同一随机序列作代表性对照。
    broad=a[:10000]
    overlap=[r for r in broad if r['sid'] in exclude]
    for name,seq in [('开发',dev),('独立',test),('全域',broad)]:
        write(D/(name+'清单.gz'),seq)
    print('frame',len(a),'remaining',len(fresh),'test',len(test),'leagues',len({r['lg'] for r in test}),'all-sample overlap prior',len(overlap),flush=True)
    print('主检验ID签名',hashlib.sha256(','.join(str(r['sid']) for r in test).encode()).hexdigest(),flush=True)
    known={r['sid']:r for src in (MARKET,BOT/'平局专项/新增盘口.jsonl.gz',OLD/'全赛程初盘.jsonl.gz',OLD/'新增初盘.jsonl.gz') for r in read(src)}
    more=[]
    for r in overlap:
        if r['sid'] in known and all(known[r['sid']][k]==r[k] for k in ('at','home','away')):
            a=known[r['sid']]
            for kind in ('eu','ah'):
                dump(r['sid'],kind,{k:a[k] for k in (('eu',) if kind=='eu' else ('ah','ou'))}|{'sid':r['sid'],'at':r['at'],'source':'prior','listed_time':a.get('listed_time')})
        else:more.append(r)
    print('missing from prior',len(more),flush=True)
    return dev+test+more
def dump(sid,k,data):
    write(W/'raw'/f'{sid}-{k}.gz',[data])
def fetch(seq,k):
    http=httpx.Client(headers=_headers,timeout=httpx.Timeout(13,connect=5),limits=httpx.Limits(max_connections=4,max_keepalive_connections=4))
    lock=threading.Lock()
    stop=threading.Event()
    clock=[0]
    def job(r):
        path=W/'raw'/f"{r['sid']}-{k}.gz"
        if path.exists():
            existing=next(read(path))
            if 'issue' in existing or 'source' in existing or 'past' in existing or 'snapshot' in existing:return 'cached'
        sid=r['sid']
        meta=dict(sid=sid,at=r['at'])
        url=(EU_URL if k=='eu' else AS_URL).format(sid)
        for i in range(3):
            if stop.is_set():return 'stopped'
            if i:time.sleep(1.3*i)
            with lock:
                next_at=max(time.monotonic(),clock[0]+.20)
                clock[0]=next_at
            time.sleep(max(0,next_at-time.monotonic()))
            if stop.is_set():return 'stopped'
            try:
                resp=http.get(url)
                if resp.status_code in (401,403,429,451):
                    stop.set()
                    print(k,'停止',resp.status_code,flush=True)
                    return 'stopped'
                if resp.status_code!=200:
                    error='HTTP'+str(resp.status_code)
                    if resp.status_code in (404,410):break
                    continue
                data=(eu_open if k=='eu' else asian_open)(resp.content,r)
                try:
                    if k=='eu':data['snapshot']=asof(resp.content,r,data)
                    else:data['past']=previous(resp.content,r)
                except (ValueError,TypeError,IndexError,KeyError):
                    data['snapshot' if k=='eu' else 'past']={} if k=='eu' else []
                    data['extra_issue']=True
                dump(sid,k,meta|data|{'read':datetime.now(ZONE).isoformat(timespec='seconds')})
                return 'ok'
            except httpx.HTTPError as e:error=type(e).__name__
            except (ValueError,KeyError,TypeError) as e:
                error=str(e).split(' ')[0][:30]
                break
        if not path.exists():dump(sid,k,meta|{'issue':error})
        return error
    now=time.monotonic()
    counts=Counter()
    with ThreadPoolExecutor(4) as ex:
        for i,ret in enumerate(ex.map(job,seq),1):
            counts[ret]+=1
            if i in (10,100,1500,len(seq)) or i%500==0:print(k,i,round(time.monotonic()-now),counts,flush=True)
    http.close()
    if stop.is_set():raise RuntimeError(k+'受限')
def run():
    if (D/'独立清单.gz').exists():
        seq={r['sid']:r for name in ('开发','独立','全域') for r in read(D/(name+'清单.gz'))}
        seq=list(seq.values())
    else:seq=plan()
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(lambda k:fetch(seq,k),('eu','ah')))
if __name__=='__main__':run()
