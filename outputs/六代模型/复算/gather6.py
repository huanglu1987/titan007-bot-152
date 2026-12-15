"""公开完场表、初盘和过去的阵容。任何临场快照及个人联系信息均不归档。"""
from pathlib import Path
import sys, re, json, time, math, threading, hashlib, gzip, os
from datetime import date,datetime,timedelta
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
S=Path(__file__).resolve().parents[1]
L=S/'数据'
U=S.parents[1]/'work/v6'
V=S.parent/'五代模型'
M6=S/'权重'
sys.path.insert(0,str(V/'复算'))
from sample import co,read,write,HISTORY,MARKET,DATA,D,digest,save,batch,V4,BOT
import titan
from titan import ZONE
from tech import fields
from calendar_extra import extract
from markets import trim
from inputs5 import eligible
from history4 import prior
MAJOR={'36','8','11','31','34'}
SECOND={'4','37','9','16','23','30','5'}
WIDE={'21','2','284','39','250','358','25','6','242','140','17','137','10','138','3','29','33','15','60','26','22','40','32','122','212','13'}
def dates6():
    seq={}
    for day in [date(2026,12,11),date(2026,12,12)]:
        raw=titan.get(titan.BASE.format('Over',day))
        more=titan.parse_calendar(raw,day,True)
        for r in more:
            if not '2026-12-11 12:00'<=r['at']<'2026-12-13 12:00' or any(a in r['league'] for a in ('室内','沙滩')):continue
            if r['sid'] in seq and seq[r['sid']]['at']!=r['at']:raise ValueError('跨页比赛时间矛盾')
            seq[r['sid']]=r
    full=sorted(seq.values(),key=lambda r:(r['at'],r['sid']))
    write(L/'末两日赛果.gz',full)
    write(L/'末两日清单.gz',[{k:v for k,v in r.items() if k not in ('hg','ag')} for r in full])
    print('末两日',len(full),Counter(batch(r['at']) for r in full),flush=True)
def get_lineup(b,r):
    s=b.decode('utf-8-sig','replace')
    num=re.search(r'var scheduleId\s*=\s*(\d+)',s)
    kick=re.search(r'var headMatchTime\s*=\s*"([0-9T:-]{16})',s)
    if not num or int(num[1])!=r['sid'] or not kick or kick[1].replace('T',' ')!=r['at']:return dict(issue='赛程不符')
    a=re.search(r'var lineupObj\s*=\s*',s)
    if not a:return dict(issue='缺阵容字段')
    d=(json.JSONDecoder().raw_decode(s,a.end())[0] or {}).get('lineup')
    if not d:return dict(issue='无阵容')
    def one(k):
        xi=[int(z['Id']) for z in d.get(k+'PlayerList') or [] if str(z.get('Id','')).isdigit() and int(z['Id'])>0]
        bench=[int(z['Id']) for z in d.get(k+'BakPlayerList') or [] if str(z.get('Id','')).isdigit() and int(z['Id'])>0]
        miss=[[int(z['Id']),z.get('injuryReson') or ''] for z in d.get(k+'Injury') or [] if str(z.get('Id','')).isdigit() and int(z['Id'])>0]
        return dict(xi=xi if len(set(xi))==len(xi)==11 else [],bench=bench,inj=miss,formation=d.get(k+'Formation') or '')
    h,a=one('home'),one('guest')
    if not (h['xi'] or a['xi'] or h['inj'] or a['inj']):return dict(issue='无记录')
    return dict(home=h,away=a)
def fetch(items,kind):
    folder=U/kind
    stop=threading.Event();mutex=threading.Lock();clock=[0]
    import httpx
    http=httpx.Client(headers=titan._headers,timeout=httpx.Timeout(12.,connect=5),limits=httpx.Limits(max_connections=4,max_keepalive_connections=4))
    def job(r):
        sid=r['sid'];p=folder/f'{sid}.gz'
        if p.exists():return next(read(p))
        url=(f'https://m.titan007.com/analy/Lineup/{sid}.htm' if kind=='line' else f'https://live.titan007.com/detail/{sid}cn.htm')
        for j in range(3):
            if stop.is_set():raise RuntimeError('站点暂停')
            if j:time.sleep(1.5*j)
            with mutex:
                moment=max(clock[0]+.205,time.monotonic());clock[0]=moment
            time.sleep(max(0.,moment-time.monotonic()))
            try:
                v=http.get(url)
                if v.status_code in (401,403,429,451):
                    stop.set();raise RuntimeError('暂停 '+str(v.status_code))
                if v.status_code!=200:
                    d={'issue':'HTTP'+str(v.status_code)}
                    if v.status_code in (404,410):break
                    continue
                d=(get_lineup if kind=='line' else fields)(v.content,r)
                break
            except (httpx.HTTPError,ValueError,KeyError,IndexError,TypeError) as e:d={'issue':type(e).__name__}
        z={k:r[k] for k in ('sid','at','lg','home','away')}|{'data':d}
        write(p,[z])
        return z
    result=[];agg=Counter()
    try:
        with ThreadPoolExecutor(4) as ex:
            for i,r in enumerate(ex.map(job,items),1):
                v=r['data'];issue=v.get('issue',v.get('reason','ok'))
                agg[issue]+=1
                if issue=='ok':
                    result.append(r)
                    if kind=='line' and (v['home']['inj'] or v['away']['inj']):agg['有伤停记录']+=1
                    if '47' in v:agg['xG']+=1
                if i in (10,100,len(items)) or i%500==0:print(kind,i,len(items),agg,flush=True)
    finally:http.close()
    write(L/('先前首发伤停.gz' if kind=='line' else '补充技术.gz'),result)
    save(L/(kind+'采集.json'),dict(agg))
def select():
    tech=[];line=[]
    for r in read(HISTORY):
        if r['at']<'2025-08-01' or r['at']>='2026-12-11 12:00':continue
        item={k:r[k] for k in ('at','sid','lg','home','away')}
        if r['lg'] in MAJOR or (r['lg'] in SECOND and r['at']>='2026-08-01'):line.append(item)
        if (r['lg'] in WIDE and r['at']>='2026-08-01') or (r['lg'] in MAJOR|SECOND and r['at']>='2026-12-11'):tech.append(item)
    print('清单',len(line),len(tech),flush=True)
    write(L/'阵容日程.gz',line);write(L/'技术日程.gz',tech)
def gather():
    seq=list(read(L/'末两日清单.gz'))
    co.W=U
    def part():
        co.fetch(seq,'ah')
        fetch(list(read(L/'阵容日程.gz')),'line')
    with ThreadPoolExecutor(3) as pool:
        tasks=[pool.submit(part),pool.submit(co.fetch,seq,'eu'),pool.submit(fetch,list(read(L/'技术日程.gz')),'tech')]
        for f in tasks:f.result()
def pack():
    rows=[]
    for r in read(L/'末两日清单.gz'):
        for tag in ('eu','ah'):
            a=next(read(U/'raw'/f"{r['sid']}-{tag}.gz"))
            assert a['at']==r['at'] and a['sid']==r['sid']
            for k in ('eu','listed_time','snapshot','ah','ou','past'):
                if k in a:r[k]=a[k]
            if 'issue' in a:r[tag+'_issue']=a['issue']
        rows.append(trim(r))
    write(L/'末两日赛前.gz',rows)
    v=eligible(rows);write(L/'末两日入选.gz',v)
    print('末两日门槛',len(rows),len(v),flush=True)
if __name__=='__main__':
    for a in sys.argv[1:]:{'dates':dates6,'select':select,'gather':gather,'pack':pack}[a]()
