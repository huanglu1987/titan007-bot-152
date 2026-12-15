"""公开胜平负合约。仅保存赛程标识和主动成交的时间、类别与量，不保存交易者。"""
from prep7 import *
from public6 import fetch_json,TAGS
from cash6 import clock_at
from datetime import timezone
import re
GAMMA='https://gamma-api.polymarket.com/markets'
FILLS='https://data-api.polymarket.com/v2/trades'
def fixtures7():
    for path in (HISTORY,L/'末两日清单.gz'):
        for r in read(path):
            if r['at']<'2026-08-01' or (path==HISTORY and r['at']>=OUT):continue
            yield {k:r[k] for k in ['sid','lg','league','home','away','at']}
def utc(t):return t.astimezone(timezone.utc).isoformat(timespec='seconds').replace('+00:00','Z')
def catalog(start,end,closed,delay=.29):
    groups={};cursor=None
    for page in range(100):
        q=dict(tag_id=100350,sports_market_types='moneyline',order='endDate',ascending='true',limit=100,
             closed='true' if closed else 'false',end_date_min=utc(start),end_date_max=utc(end))
        if cursor:q['after_cursor']=cursor
        out=fetch_json(GAMMA+'/keyset',q,delay)
        rows=out['markets']
        for m in rows:
            if m.get('sportsMarketType')!='moneyline' or not m.get('gameStartTime') or len(m.get('events') or [])!=1:continue
            e=m['events'][0];slug=e['slug']
            match=re.fullmatch(r'([a-z0-9]+)-([a-z0-9]+)-([a-z0-9]+)-(\d{4}-\d\d-\d\d)',slug)
            if not match or not m['slug'].startswith(slug+'-'):continue
            tag=m['slug'][len(slug)+1:]
            if tag not in {match[2],match[3],'draw'} or set(json.loads(m['outcomes']))!={'Yes','No'}:continue
            kick=datetime.fromisoformat(m['gameStartTime']).astimezone(ZONE).strftime('%Y-%m-%d %H:%M')
            r=groups.setdefault(slug,dict(at=kick,eid=str(e['id']),slug=slug,prefix=match[1],h=match[2],a=match[3],sides={}))
            if (r['at'],r['eid'])!=(kick,str(e['id'])):r['conflict']=True
            r['sides'][tag]=m['slug']
        nxt=out.get('next_cursor')
        if not nxt:break
        if nxt==cursor:raise ValueError('目录游标不前进')
        cursor=nxt
    else:raise ValueError('目录分页未完成')
    return [z for z in groups.values() if 'conflict' not in z and len(z['sides'])==3]
def catalogs():
    origin=datetime(2026,8,1,tzinfo=ZONE)
    def take(j):
        start=origin+timedelta(days=j)
        end=min(start+timedelta(days=7),datetime(2026,12,13,12,tzinfo=ZONE))
        path=T/'keyset'/f'{j}.gz'
        if path.exists():return list(read(path))
        r=catalog(start,end,True);write(path,r)
        print(j,len(r),flush=True)
        return r
    (T/'keyset').mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as ex:out={z['slug']:z for seq in ex.map(take,range(0,135,7)) for z in seq}
    print('总场数',len(out),Counter(r['prefix'] for r in out.values()).most_common(12),flush=True)
    write(B/'扩展市场目录.gz',sorted(out.values(),key=lambda r:r['at']))
if __name__=='__main__' and 'catalogs' in sys.argv:catalogs()

def dictionary(events):
    # 只学习相同开球时刻、相同主客位置上重复出现的映射。联赛必须一致。
    at=defaultdict(list)
    for r in fixtures7():at[r['at']].append(r)
    count=defaultdict(Counter)
    for e in events:
        for r in at[e['at']]:
            for side,name in [('h','home'),('a','away')]:
                count[e['prefix'],e[side]][r['lg'],r[name]]+=1
    leagues=defaultdict(Counter)
    for (prefix,k),values in count.items():
        for lg,n in values:
            if values[lg,n]>=2:leagues[prefix][lg]+=values[lg,n]-1
    manual={k:j[0] for k,j in TAGS.items()}
    mapping={}
    for prefix,z in leagues.items():
        ranking=z.most_common(2)
        lg,n=ranking[0]
        if n>=12 and (len(ranking)<2 or n>ranking[1][1]*2.5):mapping[prefix]=lg
    mapping.update(manual)
    def top(z):
        t=z.most_common(2)
        if not t or t[0][1]<2 or (len(t)>1 and t[0][1]<2*t[1][1]):return
        return t[0][0]
    fwd=defaultdict(Counter);back=defaultdict(Counter)
    for e in events:
        prefix=e['prefix'];lg=mapping.get(prefix)
        pool=[z for z in at[e['at']] if z['lg']==lg]
        if not pool or len(pool)>6:continue
        for r in pool:
            for k,field in [('h','home'),('a','away')]:
                fwd[prefix,e[k]][r[field]]+=1/len(pool)
                back[prefix,r[field]][e[k]]+=1/len(pool)
    tmp={}
    for (prefix,code),zs in fwd.items():
        name=top(zs)
        if name and top(back[prefix,name])==code:tmp[prefix,code]=name
    for a in json.loads((L/'球队对照.json').read_text()):
        for k,lg in manual.items():
            if a['lg']==lg:tmp.setdefault((k,a['code']),a['name'])
    names=[dict(prefix=k,lg=mapping[k],code=c,name=n) for (k,c),n in sorted(tmp.items())]
    return names,mapping,at
def match(rows,events,names):
    d={(n['prefix'],n['code']):(n['lg'],n['name']) for n in names}
    key=defaultdict(list)
    for r in rows:key[r['lg'],r['at'],r['home'],r['away']].append(r)
    result=[]
    for e in events:
        v=d.get((e['prefix'],e['h']));w=d.get((e['prefix'],e['a']))
        if not v or not w or v[0]!=w[0]:continue
        got=key[v[0],e['at'],v[1],w[1]]
        if len(got)==1:result.append(e|{k:got[0][k] for k in ['sid','lg','league','home','away','at']})
    counts=Counter(r['sid'] for r in result)
    return [r for r in result if counts[r['sid']]==1]
def map7():
    events=list(read(B/'扩展市场目录.gz'))
    names,mapping,at=dictionary(events)
    matches=match([z for day in at.values() for z in day],events,names)
    summary=Counter((e['prefix'],e['lg'],e['league']) for e in matches)
    print(len(events),len(matches),len(names),' '.join(k+'='+n+':'+str(c) for (k,lg,n),c in summary.most_common(120)))
    save(B/'市场球队映射.json',names)
    write(B/'扩展市场赛程.gz',matches)
def fills7(seq,cutoff,threshold=10,delay=.35):
    # 仅主动成交。API 的时间过滤只适用于用户查询，故在本机校验每笔时间。
    assert 0<len(seq)<=20 and len({r['eid'] for r in seq})==len(seq)
    key={r['slug']:{r['sides'][a]:i for i,a in enumerate([r['h'],'draw',r['a']])} for r in seq}
    amounts={k:[] for k in key}
    start=cutoff-48*3600
    last=None;cursor=None
    for i in range(300):
        q=dict(event_id=','.join(str(r['eid']) for r in seq),limit=1000,taker_only='true',filter_type='CASH',filter_amount=threshold)
        if cursor:q['cursor']=cursor
        data=fetch_json(FILLS,q,delay)
        for item in data['data']:
            stamp=int(item['timestamp']);slug=item['event_slug']
            if last is not None and stamp>last:raise ValueError('成交顺序异常')
            last=stamp
            if slug not in key:raise ValueError('市场编号不符')
            if not start<=stamp<cutoff or item['slug'] not in key[slug]:continue
            if item['side'] not in ['BUY','SELL'] or item['outcome'] not in ['Yes','No']:continue
            amount=float(item['price'])*float(item['size'])
            if not math.isfinite(amount) or not 0<float(item['price'])<=1 or amount<threshold:continue
            sign=1 if (item['side']=='BUY')==(item['outcome']=='Yes') else -1
            amounts[slug].append([stamp,key[slug][item['slug']],sign,round(amount,5)])
        if not data['pagination'].get('has_more') or last is not None and last<start:break
        nxt=data['pagination'].get('next_cursor')
        if not nxt or nxt==cursor or not data['data']:raise ValueError('成交分页中断')
        cursor=nxt
    else:raise ValueError('成交超出分页预算')
    return [dict(sid=r['sid'],slug=r['slug'],eid=r['eid'],start=start,end=cutoff,fills=amounts[r['slug']]) for r in seq]
def collect():
    folder=T/'fills';folder.mkdir(exist_ok=True)
    want=set(load6()['sid'])|set(r['sid'] for r in select())
    old={r['sid']:r for r in read(L/'市场赛程对照.gz') if r['at']>='2026-08-01' and r['sid'] in want}
    for r in read(B/'扩展市场赛程.gz'):
        if r['sid'] not in want:continue
        if r['sid'] in old:assert r['slug']==old[r['sid']]['slug']
        old[r['sid']]=r
    days=defaultdict(list)
    # 保留两段交易均有覆盖、至少3笔的原50门槛。覆盖不足时按午报前可知情况细查到10。
    covered={z['sid'] for z in read(L/'午前市场成交.gz') if len(z['fills'])>=3 and
             min(q[0] for q in z['fills'])<z['end']-86400<=max(q[0] for q in z['fills'])}
    for r in old.values():
        if r['sid'] not in covered:days[batch(r['at'])].append(r)
    write(B/'资金赛程.gz',sorted(old.values(),key=lambda r:r['at']))
    jobs=[(day,seq[i:i+8]) for day,seq in sorted(days.items()) for i in range(0,len(seq),8)]
    print('拟采市场',len(old),'批次',len(jobs),flush=True)
    def take(pair):
        day,seq=pair
        path=folder/(str(seq[0]['sid'])+'.gz')
        if path.exists():
            v=list(read(path))
            if {a['sid'] for a in v}=={a['sid'] for a in seq}:return v
        out=fills7(seq,clock_at(day+' 12:00'),10,.28)
        write(path,out)
        return out
    result=[]
    with ThreadPoolExecutor(3) as ex:
        for j,a in enumerate(ex.map(take,jobs),1):
            result.extend(a)
            if j in [1,5,len(jobs)] or j%50==0:print(j,len(result),sum(len(r['fills']) for r in result),flush=True)
    write(B/'扩展成交.gz',result)
if __name__=='__main__':
    if 'map' in sys.argv:map7()
    if 'collect' in sys.argv:collect()
