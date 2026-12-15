"""隔离前八代候选与有真实成交市场映射的留出比赛。样本冻结不保存比分。"""
from pathlib import Path
import sys
J=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(J.parent/'八代模型/复算'))
from score8 import *
from live7 import last_quotes,valid_euro
import httpx
Y=J.parents[1]/'work/v9'
I=J/'数据'
W9=J/'权重'
START9='2026-08-01 12:00'
END9='2026-12-13 12:00'
def sample():
    if (J/'清单锁定.json').exists():return
    seen=set(load8()['sid'])
    for path in [D/'全域清单.gz',D/'独立清单.gz',DATA/'追加抽样.gz',L/'统一赛前.gz',MARKET,BOT/'平局专项/新增盘口.jsonl.gz',
                 co.OLD/'全赛程初盘.jsonl.gz',co.OLD/'新增初盘.jsonl.gz',B/'新抽赛程.gz',A/'新抽赛程.gz']:
        seen.update(z['sid'] for z in read(path))
    for folder in ['draw31/fresh','prices','bands/raw','runtime/odds','t24/raw']:
        seen.update(int(re.match(r'\d+',p.name)[0]) for p in (T.parent/folder).glob('*.gz') if p.name[:1].isdigit())
    recent=[z for z in read(B/'扩展市场赛程.gz') if START9<=z['at']<END9 and z['sid'] not in seen]
    early={r['sid'] for r in read(A/'临场成交.gz')}
    training=[z for z in read(B/'赛前字段.gz') if z['at']<prior(START9) and z['sid'] in early]
    assert len(set(z['sid'] for z in training+recent))==len(training)+len(recent)
    for name,seq in [('新组',recent),('旧训练',training)]:
        write(I/(name+'.gz'),sorted(seq,key=lambda r:(r['at'],r['sid'])))
    meta=dict(at=now6(),new=len(recent),training=len(training),month=dict(Counter(batch(z['at'])[:7] for z in recent)),
              test=digest(I/'新组.gz'),train=digest(I/'旧训练.gz'),until=prior(START9),start=START9,end=END9)
    save(J/'清单锁定.json',meta);print(meta,flush=True)
def plan():
    m=json.loads((J/'清单锁定.json').read_text())
    assert m['test']==digest(I/'新组.gz') and m['train']==digest(I/'旧训练.gz')
    return list(read(I/'旧训练.gz')),list(read(I/'新组.gz'))
def quote(r,raw):
    v=titan.eu_open(raw,r)
    if v['listed_time']!=r['at']:raise ValueError('开赛时间不符')
    cut=batch(r['at'])+' 12:00'
    kick=datetime.fromisoformat(r['at']);t=kick-timedelta(minutes=15)
    eu={k:z for k,z in valid_euro({'eu':v['eu'],'at':r['at']}).items() if z[3]<cut}
    out=dict(eu=eu,batch=batch(r['at']))
    if len(eu)<5:return out
    for key,dt in [('noon',datetime.fromisoformat(cut)),('pre',t),('delay',t+timedelta(minutes=5)),('before',t-timedelta(hours=2))]:
        when=(dt-timedelta(minutes=1)).strftime('%Y-%m-%d %H:%M')
        out[key]=last_quotes(raw,eu,when)
    return out
def prices():
    train,hold=plan()
    todo=train+hold
    q=threading.Lock();stop=threading.Event();stamp=[0.]
    def job(r):
        sid=r['sid'];dest=Y/'prices'/f'{sid}.gz'
        if dest.exists():return next(read(dest))
        if stop.is_set():raise RuntimeError('数据源暂停')
        z={k:r[k] for k in ['sid','lg','league','home','away','at']}
        for j in range(3):
            if j:time.sleep(j*1.4)
            with q:
                moment=max(stamp[0]+.206,time.monotonic());stamp[0]=moment
            time.sleep(max(0.,moment-time.monotonic()))
            if stop.is_set():raise RuntimeError('数据源暂停')
            try:
                response=client.get(titan.EU_URL.format(sid))
                if response.status_code in (401,403,429,451):stop.set();raise RuntimeError('数据端暂停 '+str(response.status_code))
                if response.status_code==200 and len(response.content)>100:
                    z.update(quote(r,response.content));break
                problem=f'HTTP{response.status_code}/{len(response.content)}'
                if response.status_code in (404,410):break
            except (KeyError,IndexError,ValueError,TypeError) as exc:problem=type(exc).__name__+' '+str(exc)[:45];break
            except httpx.HTTPError as exc:problem=type(exc).__name__
        if 'eu' not in z:z['issue']=problem
        z['read_at']=now6()
        write(dest,[z]);return z
    print('报价',len(todo),flush=True)
    with httpx.Client(headers=titan._headers,timeout=httpx.Timeout(15,connect=6)) as client,ThreadPoolExecutor(4) as ex:
        for name,part in [('旧训练',train),('新组',hold)]:
            out=[]
            for j,v in enumerate(ex.map(job,part),1):
                out.append(v)
                if j==10 or j==len(part) or j%500==0:
                    print(name,j,sum(len(v.get('eu',{}))>=5 for v in out),Counter(z.get('issue','ok') for z in out).most_common(4),flush=True)
            write(I/(name+'报价.gz'),out)
def trades():
    _,hold=plan()
    grouped=defaultdict(list)
    for r in hold:grouped[batch(r['at'])].append(r)
    jobs=[v[k:k+8] for v in grouped.values() for k in range(0,len(v),8)]
    print('资金组',len(jobs),flush=True)
    def job(seq):
        dest=Y/'flow'/(str(seq[0]['sid'])+'.gz')
        if dest.exists():
            row=list(read(dest));assert {v['sid'] for v in row}=={v['sid'] for v in seq};return row
        end={r['sid']:clock_at(r['at'])-900 for r in seq}
        raw=flow7.fills7(seq,max(end.values()),50,.32)
        for z in raw:
            t=end[z['sid']];start=t-86400
            assert start>=z['start'] and t<=z['end']
            z.update(start=start,end=t,fills=[a for a in z['fills'] if start<=a[0]<t])
        write(dest,raw);return raw
    out=[]
    with ThreadPoolExecutor(3) as ex:
        for j,items in enumerate(ex.map(job,jobs),1):
            out.extend(items)
            if j in [1,10,len(jobs)] or j%100==0:print(j,len(out),sum(len(v['fills']) for v in out),flush=True)
    assert len(set(v['sid'] for v in out))==len(hold)
    write(I/'新组成交.gz',out)
if __name__=='__main__':
    {'sample':sample,'prices':prices,'trades':trades}[sys.argv[1]]()
