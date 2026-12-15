"""遵守已有读速并保留断点，拒绝时间错位或来源无法验证的比赛。"""
from source10 import *
def roster():
    plan=rd(K/'扩展样本锁定.json')
    for name,h in plan['files'].items():assert digest(K/name)==h,name
    return list(read(D10/'extra.gz'))
def choose():
    f=K/'扩展样本锁定.json'
    assert not f.exists()
    v=list(read(D10/'extra.gz'))
    assert not set(t['sid'] for t in v)&(set(get9('hold')['sid'])|set(get9('train')['sid'])|set(np.load(I/'旧组特征.npz')['sid']))
    assert min(t['at'] for t in v)>max(get9('train')['at']) and all(not set(t)&{'hg','ag','score','y'} for t in v)
    fs=[D10/p for p in ['球探无比分赛程.gz','球队对照.json','全部匹配.gz','extra.gz','此前目录.gz']]+[K/'复算/match10.py',K/'复算/source10.py']
    commit10(f,dict(at=now6(),n=len(v),months=dict(Counter(r['at'][:7] for r in v)),leagues=len({r['lg'] for r in v}),
      label='固定选择2026年5月27日中午至12月13日中午之前全部扩展市场比赛，排除第九轮训练与评分、已尝试采集的旧编号。赛程匹配只用队名、时刻和赛事。',files={str(z.relative_to(K)):digest(z) for z in fs}))
    print('locked',len(v),flush=True)
def cash():
    grouped=defaultdict(list)
    rows=roster()
    for r in rows:grouped[batch(r['at'])].append(r)
    jobs=[v[k:k+10] for v in grouped.values() for k in range(0,len(v),10)]
    print('jobs',len(jobs),now6(),flush=True)
    def run(seq):
        p=X/'money'/f"{seq[0]['sid']}.gz"
        if p.exists():
            v=list(read(p));assert [t['sid'] for t in v]==[r['sid'] for r in seq]
            return v
        cutoff={r['sid']:clock_at(r['at'])-900 for r in seq}
        out=flow7.fills7(seq,max(cutoff.values()),50,.35)
        for v in out:
            stop=cutoff[v['sid']];first=stop-86400
            assert v['start']<=first<stop<=v['end']
            v.update(start=first,end=stop,fills=[q for q in v['fills'] if first<=q[0]<stop])
        gz(p,out);return out
    complete=[]
    with ThreadPoolExecutor(3) as ex:
        for i,chunk in enumerate(ex.map(run,jobs),1):
            complete.extend(chunk)
            if i in (1,5,10,len(jobs)) or i%100==0:print(now6(),i,len(complete),sum(len(t['fills']) for t in complete),flush=True)
    assert [z['sid'] for z in complete]==[z['sid'] for z in rows]
    gz(D10/'扩展成交.gz',complete)
def price():
    rows=roster()
    lock=threading.Lock();stop=threading.Event();tick=[0.]
    def fetch(item):
        sid=item['sid'];fn=X/'price'/f'{sid}.gz'
        if fn.exists():
            q=next(read(fn));assert q['sid']==sid and q['at']==item['at'];return q
        q={k:item[k] for k in ('sid','at','lg','league','home','away')}
        for i in range(3):
            if i:time.sleep(1.+1.5*i)
            with lock:goal=tick[0]=max(time.monotonic(),tick[0]+.206)
            time.sleep(max(0,goal-time.monotonic()))
            if stop.is_set():raise RuntimeError('来源暂停')
            try:
                resp=c.get(titan.EU_URL.format(sid))
                if resp.status_code in (401,403,429,451):stop.set();raise RuntimeError('访问暂停 '+str(resp.status_code))
                if resp.status_code==200 and len(resp.content)>100:
                    q.update(quote(item,resp.content));break
                issue='HTTP '+str(resp.status_code)
                if resp.status_code in (404,410):break
            except (ValueError,IndexError,KeyError,TypeError) as exc:issue=str(exc)[:60];break
            except httpx.HTTPError as exc:issue=type(exc).__name__
        if 'eu' not in q:q['issue']=issue
        q.update(read=now6());gz(fn,[q]);return q
    out=[];start=now6()
    print(start,len(rows),flush=True)
    with httpx.Client(headers=titan._headers,timeout=httpx.Timeout(15,connect=6)) as c,ThreadPoolExecutor(4) as ex:
        for i,v in enumerate(ex.map(fetch,rows),1):
            out.append(v)
            if i in (1,10,len(rows)) or i%400==0:
                print(now6(),i,sum(len(r.get('eu',{}))>=5 for r in out),Counter(r.get('issue','ok') for r in out).most_common(4),flush=True)
    assert [v['sid'] for v in out]==[r['sid'] for r in rows]
    gz(D10/'扩展报价.gz',out)
if __name__=='__main__':
    for key in sys.argv[1:]:{'prices':price,'cash':cash,'choose':choose}[key]()
