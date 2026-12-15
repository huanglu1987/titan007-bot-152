"""仅读取公开赛事目录。以赛前双方、联赛、开球时刻建立跨站比赛号映射。"""
from gather6 import *
import httpx
TAGS={'epl':('36',82),'lal':('31',780),'sea':('34',101962),'fl1':('11',102070),'bun':('8',1494),
      'elc':('37',102643),'ere':('16',101735),'por':('23',101772),'bra':('4',102648),'tur':('30',102564),
      'bl2':('9',102864),'mls':('21',100100),'el1':('39',104319),'el2':('35',104320),'es2':('33',102866),
      'ucl':('103',1234),'uel':('113',101787)}
CLIENT=httpx.Client(timeout=httpx.Timeout(24,connect=7),limits=httpx.Limits(max_connections=4,max_keepalive_connections=4))
mutex=threading.Lock();clock=[0];STOP=threading.Event()
def fetch_json(url,params,delay):
    for i in range(3):
        if STOP.is_set():raise RuntimeError('取得限流回复后暂停')
        with mutex:
            now=max(time.monotonic(),clock[0]+delay);clock[0]=now
        time.sleep(max(0,now-time.monotonic()))
        try:
            r=CLIENT.get(url,params=params)
            if r.status_code in (401,403,429,451):
                STOP.set();raise RuntimeError('数据端暂停 '+str(r.status_code))
            if r.status_code==200:return r.json()
            reason='HTTP '+str(r.status_code)
            if 400<=r.status_code<500:break
        except (httpx.HTTPError,ValueError) as e:reason=type(e).__name__
        time.sleep(1.5*(i+1))
    raise ValueError(reason)
def catalog(key):
    path=U/(key+'-events.gz')
    if path.exists():return list(read(path))
    lg,tag=TAGS[key]
    groups={}
    periods=[('2025-09-01','2026-01-01'),('2026-01-01','2026-06-15'),('2026-06-15','2026-12-14')] if lg in MAJOR else [('2026-08-01','2026-12-14')]
    for start,end in periods:
        for offset in range(0,5000,100):
            q=dict(closed='true',limit=100,offset=offset,sports_market_types='moneyline',tag_id=tag,
                end_date_min=start+'T00:00:00Z',end_date_max=end+'T00:00:00Z',order='endDate',ascending='true')
            try:ms=fetch_json('https://gamma-api.polymarket.com/markets',q,.23)
            except ValueError as e:
                print('目录读取异常',key,start,offset,str(e),flush=True)
                continue
            for m in ms:
                if m.get('sportsMarketType')!='moneyline' or len(m.get('events',[]))!=1 or not m.get('gameStartTime'):continue
                ev=m['events'][0];slug=ev['slug']
                x=re.fullmatch(r'([a-z0-9]+)-([a-z0-9]+)-([a-z0-9]+)-(\d{4}-\d\d-\d\d)',slug)
                if not x or x[1]!=key or not m['slug'].startswith(slug+'-'):continue
                tag2=m['slug'][len(slug)+1:]
                if tag2 not in (x[2],x[3],'draw'):continue
                if set(json.loads(m.get('outcomes','[]')))!={'Yes','No'}:continue
                at=datetime.fromisoformat(m['gameStartTime']).astimezone(ZONE).strftime('%Y-%m-%d %H:%M')
                z=groups.setdefault(slug,dict(eid=ev['id'],slug=slug,at=at,lg=lg,h=x[2],a=x[3],title=ev['title'],sides={}))
                if z['at']!=at or z['eid']!=ev['id']:z['conflict']=True;continue
                z['sides'][tag2]=m['slug']
            if len(ms)<100:break
    good=[r for r in groups.values() if len(r['sides'])==3 and 'conflict' not in r]
    print(key,'完整胜平负',len(good),'总赛事',len(groups),flush=True)
    write(path,good)
    return good
def fixtures():
    for src in [HISTORY,L/'末两日清单.gz']:
        for r in read(src):
            if r['at']<'2025-08-01' or (src==HISTORY and r['at']>='2026-12-11 12:00'):continue
            yield {k:r[k] for k in ['sid','at','home','away','lg','league']}
def assign(events):
    by_time=defaultdict(list);others=defaultdict(list)
    for r in fixtures():by_time[r['lg'],r['at']].append(r)
    for e in events:others[e['lg'],e['at']].append(e)
    links=defaultdict(Counter);rev=defaultdict(Counter)
    def register(e,r):
        for col,t in [('home','h'),('away','a')]:
            links[e['lg'],e[t]][r[col]]+=1
            rev[r['lg'],r[col]][e[t]]+=1
    for k,seq in others.items():
        if len(by_time[k])==len(seq)==1:register(seq[0],by_time[k][0])
    names={}
    def best(v):
        if not v:return
        a=v.most_common(2)
        if a[0][1]<2 or (len(a)>1 and a[0][1]<3*a[1][1]):return
        return a[0][0]
    for (lg,key),v in links.items():
        zh=best(v)
        if zh and best(rev[lg,zh])==key:names[lg,key]=zh
    out=[]
    for e in events:
        want=(names.get((e['lg'],e['h'])),names.get((e['lg'],e['a'])))
        found=[r for r in by_time[e['lg'],e['at']] if (r['home'],r['away'])==want]
        if len(found)==1:out.append(e|found[0])
    cnt=Counter(r['sid'] for r in out)
    out=[r for r in out if cnt[r['sid']]==1]
    print('已对齐',len(out),Counter(r['league'] for r in out),flush=True)
    write(L/'市场赛程对照.gz',out)
    save(L/'球队对照.json',[dict(lg=k[0],code=k[1],name=v,frequency=links[k][v]) for k,v in sorted(names.items())])
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:events=[z for seq in pool.map(catalog,TAGS) for z in seq]
    assign(events)
