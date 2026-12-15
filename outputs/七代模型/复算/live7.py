"""记录实际收到的赛前字段。与历史完场、训练标签和 ORCA 报告完全分开。"""
from flow7 import *
from public6 import CLIENT
from availability6 import summarize
from predict import valid_euro
from judge import to_csv
import fcntl, argparse
from concurrent.futures import as_completed
import httpx
_mobile_lock=threading.Lock()
_mobile_next=[0.]
def pace_mobile():
    with _mobile_lock:
        t=max(_mobile_next[0],time.monotonic())
        _mobile_next[0]=t+.56
    time.sleep(max(0,t-time.monotonic()))

LIVE=G/'赛前快照'
FIELDS=['比赛ID','开球北京时间','赛事','主队','客队','欧赔取得时间','有效初赔','最低初赔','1.50至低于1.80','可核对新报价',
        '亚盘取得时间','初始亚盘数','阵容取得时间','主名单人数','客名单人数','主伤停条目','客伤停条目','英超状态时间',
        '成交取得时间','48小时达标笔数','前24小时','后24小时','全部已取字段早于当次午报','资料说明']
def instant():return datetime.now(ZONE)
def stamp():return instant().isoformat(timespec='seconds')
def before(at,kick):return datetime.fromisoformat(at).timestamp()<clock_at(kick)
def last_quotes(raw,eu,when):
    text=raw.decode('utf-8-sig','replace')
    def lines(k):
        z=re.search(r'\bvar '+k+r'\s*=\s*(?:new )?Array\((.*?)\);',text)
        return re.findall(r'"([^"]+)"',z[1]) if z else []
    details={}
    for t in lines('gameDetail'):
        key,_,v=t.partition('^')
        details[key]=None if key in details else v
    result={}
    for t in lines('game'):
        code,key,*_=t.split('|')
        if code not in eu or not details.get(key):continue
        try:
            seq=[]
            for token in details[key].rstrip(';').split(';'):
                a=token.split('|')
                at=a[7]+'-'+a[3]
                datetime.fromisoformat(at)
                z=list(map(float,a[:3]))
                if len(a)!=8 or not (1<min(z)<=max(z)<=1000 and .93<=sum(1/x for x in z)<=1.4):raise ValueError
                if at<=when:seq.append(z+[at])
            if not seq or seq[-1]!=eu[code] or any(a[-1]<b[-1] for a,b in zip(seq,seq[1:])):continue
            if any(a[3]==seq[0][3] and a[:3]!=seq[0][:3] for a in seq[1:]):continue
            result[code]=seq[0]
        except (ValueError,KeyError,IndexError,TypeError):continue
    return result
def observations(base,hours=None):
    end=base+timedelta(hours=hours or 26)
    first=base.date()-timedelta(days=int(base.hour<11))
    last=end.date()-timedelta(days=int(end.hour<10))
    pool={};bad=set();issues=[]
    for j in range((last-first).days+1):
        day=first+timedelta(j)
        try:rows=titan.calendar(day)
        except ValueError as exc:
            issues.append(day.isoformat()+' '+str(exc)[:80])
            if re.search('HTTP (401|403|429|443|451)',str(exc)):break
            continue
        for r in rows:
            gap=(clock_at(r['at'])-base.timestamp())/60
            if gap<=1 or gap>60*(hours or 26) or '室内' in r['league'] or '沙滩' in r['league']:continue
            if hours is None and base.hour!=11 and not (gap<=72 or 278<gap<=350 or 660<gap<=732 or 1370<gap<=1442):continue
            sid=r['sid']
            if r.get('status') or (sid in pool and any(r[k]!=pool[sid][k] for k in ['at','home','away','lg'])):
                bad.add(sid);continue
            r['calendar_at']=stamp()
            pool[sid]=r
    return sorted((r for i,r in pool.items() if i not in bad),key=lambda r:(r['at'],-r['major'],r['sid'])),issues
def injury_page(raw,r):
    s=raw.decode('utf-8-sig','replace')
    state=re.search(r'var matchState\s*=\s*(-?\d+)',s)
    league=re.search(r'var SclassID\s*=\s*"(\d+)"',s)
    if not state or state[1]!='0' or not league or league[1]!=r['lg']:raise ValueError('阵容页面状态或赛事不符')
    a=gather6.get_lineup(raw,r)
    if 'issue' in a:raise ValueError(a['issue'])
    return a
def take_one(row,blocked,deadline=None):
    r=row.copy();r.update(batch=batch(r['at']),errors={})
    def get(tag,url):
        if deadline and instant()>=deadline:raise ValueError('午报前截止，等待后续批次')
        if blocked[tag].is_set():raise ValueError('来源已暂停')
        if tag=='阵容':pace_mobile()
        if blocked[tag].is_set():raise ValueError('来源已暂停')
        if not before(stamp(),r['at']):raise ValueError('已到开球时间')
        try:raw=titan.get(url,tries=1 if tag=='阵容' else 2)
        except ValueError as e:
            if re.search('HTTP (401|403|429|443|451)',str(e)):blocked[tag].set()
            raise
        t=stamp()
        if not before(t,r['at']):raise ValueError('返回时已开球')
        return raw,t
    def fail(key,e):r['errors'][key]=str(e)[:100]
    try:
        raw,t=get('欧赔',titan.EU_URL.format(r['sid']))
        eu=titan.eu_open(raw,r)
        if eu['listed_time']!=r['at']:raise ValueError('时间无法精确核对')
        r.update(eu=eu['eu'],eu_fetched=t)
        r['eu']=valid_euro(r)
        r['snapshot']=last_quotes(raw,r['eu'],t[:16].replace('T',' '))
    except (ValueError,IndexError,TypeError,KeyError) as e:fail('欧赔',e)
    if len(r.get('eu',{}))<5:return r
    try:
        raw,t=get('阵容',f"https://m.titan007.com/analy/Lineup/{r['sid']}.htm")
        r['line']=injury_page(raw,r);r['line_at']=t
    except (ValueError,IndexError,TypeError,KeyError) as e:fail('阵容',e)
    try:
        raw,t=get('阵容',titan.AS_URL.format(r['sid']))
        r.update(titan.asian_open(raw,r),asian_at=t)
    except (ValueError,IndexError,TypeError,KeyError) as e:fail('亚盘',e)
    return r
def market_names():
    m=B/'市场球队映射.json'
    if m.exists():return json.loads(m.read_text())
    return [r|dict(prefix=k) for r in json.loads((L/'球队对照.json').read_text()) for k,(lg,_) in TAGS.items() if lg==r['lg']]
def live_market(rows,base,issues,names=None):
    if not rows:return {}
    try:
        events=catalog(base-timedelta(hours=2),datetime.fromisoformat(rows[-1]['at']).replace(tzinfo=ZONE)+timedelta(hours=6),False,.5)
        active=match(rows,events,market_names() if names is None else names)
    except (RuntimeError,ValueError,KeyError,TypeError) as e:
        issues.append('公开市场目录 '+str(e)[:65]);return {}
    active.sort(key=lambda z:z['at'])
    result={}
    for i in range(0,len(active),6):
        seq=[r for r in active[i:i+6] if clock_at(r['at'])>instant().timestamp()]
        if not seq:continue
        try:
            now=int(instant().timestamp())
            trades=fills7(seq,now,10,.48)
            t=stamp()
            for e,v in zip(seq,trades):
                if before(t,e['at']):result[e['sid']]=v|dict(captured_at=t)
        except (RuntimeError,ValueError,TypeError,KeyError) as e:
            issues.append('公开成交 '+str(e)[:65])
            if isinstance(e,RuntimeError):break
    return result
def availability(rows,issues):
    if not any(r['lg']=='36' for r in rows):return {}
    try:
        resp=CLIENT.get('https://fantasy.premierleague.com/api/bootstrap-static/')
        if resp.status_code!=200:raise ValueError('HTTP '+str(resp.status_code))
        now=instant()
        d=summarize(resp.json(),now)
        if not d:raise ValueError('英超队名映射不完整')
        return {r['sid']:dict(captured_at=now.isoformat(timespec='seconds'),teams={r[k]:d[r[k]] for k in ('home','away')}) for r in rows
              if r['lg']=='36' and now.timestamp()<clock_at(r['at']) and all(r[k] in d for k in ('home','away'))}
    except (httpx.HTTPError,ValueError,KeyError,TypeError) as e:
        issues.append('英超出勤 '+str(e)[:70]);return {}
def times(r):
    ts=[r[k] for k in ('calendar_at','eu_fetched','line_at','asian_at') if k in r]
    return ts+[r[k]['captured_at'] for k in ('money','fpl') if k in r]
def grade(r):
    return round(min(sum(a[i] for a in r['eu'].values())/len(r['eu']) for i in range(3)),10)
def noon_ok(r):return all(before(t,r['batch']+' 12:00') for t in times(r))
def verify_live(r):
    assert len(r['eu'])>=5 and valid_euro(r)==r['eu']
    assert not set(r)&{'hg','ag','score','target','result','y'}
    assert all(before(t,r['at']) for t in times(r))
    assert all(r['eu'][c][3]<=v[3]<=r['eu_fetched'][:16].replace('T',' ') for c,v in r['snapshot'].items())
    if 'money' in r:
        m=r['money']
        assert m['sid']==r['sid'] and m['end']<=datetime.fromisoformat(m['captured_at']).timestamp()
        assert all(m['start']<=t<m['end'] and k in (0,1,2) and s in (-1,1) and v>=10 for t,k,s,v in m['fills'])
def line_csv(r):
    l=r.get('line');m=r.get('money')
    pos=lambda k:[len(l[a][k]) for a in ('home','away')] if l else ['','']
    def split():
        if not m:return ['','','']
        n=len(m['fills']);e=sum(v[0]<m['end']-86400 for v in m['fills'])
        return [n,e,n-e]
    x=grade(r)
    return [r['sid'],r['at'],r['league'],r['home'],r['away'],r['eu_fetched'],len(r['eu']),round(x,6),int(1.50<=x<1.80),len(r['snapshot']),
      r.get('asian_at',''),len(r.get('ah',{})),r.get('line_at',''),*pos('xi'),*pos('inj'),r.get('fpl',{}).get('captured_at',''),
      (m or {}).get('captured_at',''),*split(),int(noon_ok(r)),' / '.join(str(k)+' '+v for k,v in r['errors'].items())]
def check(folder):
    meta=json.loads((folder/'核验.json').read_text())
    assert all(digest(folder/k)==v for k,v in meta['files'].items())
    rows=list(read(folder/'赛前.gz'))
    assert len(rows)==len(set(r['sid'] for r in rows))==meta['合格']
    for r in rows:verify_live(r)
    return meta
def run(hours=None,trial=False,names=None):
    start=instant()
    if hours is None and not trial:
        latest=sorted(LIVE.glob(start.strftime('%Y%m%d/%H*/核验.json')))
        if latest:
            info=check(latest[-1].parent)
            if info.get('regular') and not info.get('问题') and not info.get('暂停'):
                print('该小时快照已采集并复核',latest[-1])
                return
    dest=LIVE/start.strftime('%Y%m%d')/start.strftime('%H%M%S_%f')
    dest.mkdir(parents=True)
    rows,issues=observations(start,hours)
    print('采集开始',start.isoformat(timespec='seconds'),'候选',len(rows),flush=True)
    deadline=start.replace(minute=51,second=30,microsecond=0) if start.hour==11 and hours is None else None
    stops={k:threading.Event() for k in ('欧赔','阵容')}
    with ThreadPoolExecutor(6) as ex:
        market=ex.submit(live_market,rows,start,issues,names)
        availability0=ex.submit(availability,rows,issues)
        def chunk(part):
            with ThreadPoolExecutor(4) as worker:return list(worker.map(lambda r:take_one(r,stops,deadline),part))
        games=chunk(rows)
        money=market.result();fpl=availability0.result()
    reject=[];kept=[]
    for r in games:
        sid=r['sid']
        if len(r.get('eu',{}))<5:
            reject.append(dict(sid=sid,at=r['at'],companies=len(r.get('eu',{})),issue=r['errors'].get('欧赔','不足五家')))
            continue
        if sid in money:r['money']=money[sid]
        if sid in fpl:r['fpl']=fpl[sid]
        verify_live(r);kept.append(r)
    write(dest/'赛前.gz',kept);write(dest/'跳过.gz',reject)
    to_csv(dest/'快照清单.csv',FIELDS,[line_csv(r) for r in kept])
    c=dict(regular=hours is None and not trial,start=start.isoformat(timespec='seconds'),end=stamp(),zone='Asia/Shanghai',候选=len(rows),合格=len(kept),跳过=len(reject),
        专项=sum(1.50<=grade(r)<1.80 for r in kept),午报之前=sum(noon_ok(r) for r in kept),阵容页=sum('line' in r for r in kept),
        双方11人=sum('line' in r and all(len(r['line'][k]['xi'])==11 for k in ('home','away')) for r in kept),
        含伤停条目=sum('line' in r and any(r['line'][k]['inj'] for k in ('home','away')) for r in kept),
        英超状态=sum('fpl' in r for r in kept),市场匹配=sum('money' in r for r in kept),
        存在成交=sum(bool(r.get('money',{}).get('fills')) for r in kept),总笔数=sum(len(r.get('money',{}).get('fills',[])) for r in kept),
        双时段成交=sum('money' in r and min(line_csv(r)[20:22])>0 for r in kept),
        错误=dict(Counter(k+' '+s for r in games for k,s in r['errors'].items())),问题=issues,
        暂停=[k for k,v in stops.items() if v.is_set()],files={k:digest(dest/k) for k in ['赛前.gz','跳过.gz','快照清单.csv']})
    save(dest/'核验.json',c)
    print(dest,json.dumps(check(dest),ensure_ascii=False),flush=True)
    if c['暂停'] or issues or (rows and not kept and len(reject)>0 and any('午报前截止' in r['issue'] for r in reject)) or rows and not kept and all('欧赔' in r['errors'] for r in games):raise SystemExit(2)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--names',type=Path);ap.add_argument('--hours',type=float);ap.add_argument('--check',action='store_true');ap.add_argument('--trial',action='store_true');args=ap.parse_args()
    if args.check:
        for p in sorted(LIVE.glob('*/*/核验.json')):print(p,check(p.parent)['合格'])
    else:
        with (LIVE/'采集.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:print('已有采集正在运行');sys.exit(0)
            names=json.loads(args.names.read_text()) if args.names else None
            run(args.hours,args.trial,names)
