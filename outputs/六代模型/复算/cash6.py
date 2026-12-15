"""逐场归并公开市场的主动成交。只保留早于截点的时间、方向、交易额，忽略所有参与者信息。"""
from public6 import *
FOLDER=U/'trades'
def clock_at(t):
    return int(datetime.fromisoformat(t).replace(tzinfo=ZONE).timestamp())
def transaction(a,key,start,end):
    tm=a['timestamp']
    if not start<=tm<end or a.get('slug') not in key:return
    if a.get('side') not in ('BUY','SELL') or a.get('outcome') not in ('Yes','No'):return
    price=float(a['price']);size=float(a['size'])
    amount=price*size
    if not (0.<price<=1. and math.isfinite(amount) and amount>=49.999):return
    # 买Yes或卖No记为主动支持该结果，反向操作记为主动反对。
    sign=1 if (a['side']=='BUY')==(a['outcome']=='Yes') else -1
    return [int(tm),int(key[a['slug']]),sign,round(amount,5)]
def capture(r,limit=None):
    end=clock_at(batch(r['at'])+' 12:00')
    if limit is not None:end=min(end,limit)
    start=end-48*3600
    key={r['sides'][n]:i for i,n in enumerate([r['h'],'draw',r['a']])}
    trades=[];marker=None;last=None;cnt=0
    q=dict(event_id=r['eid'],limit=1000,taker_only='true',filter_type='CASH',filter_amount=50)
    while True:
        if marker:q['cursor']=marker
        z=fetch_json('https://data-api.polymarket.com/v2/trades',q,.235)
        a=z['data']; cnt+=1
        for x in a:
            if last is not None and x['timestamp']>last:raise ValueError('时间排序异常')
            last=x['timestamp']
            if x.get('event_slug')!=r['slug']:raise ValueError('场次不符')
            tx=transaction(x,key,start,end)
            if tx:trades.append(tx)
        if (last is not None and last<start) or not z['pagination'].get('has_more'):break
        marker=z['pagination'].get('next_cursor')
        if not marker or not a:raise ValueError('分页不完整')
    return {'sid':r['sid'],'start':start,'end':end,'slug':r['slug'],'eid':r['eid'],'fills':trades,'pages':cnt}
def make():
    FOLDER.mkdir(exist_ok=True)
    known={a['sid'] for name in ['开发','原组','追加','存档'] for a in read(DATA/(name+'入选.gz'))}
    known.update(r['sid'] for r in read(L/'末两日清单.gz'))
    queue=[r for r in read(L/'市场赛程对照.gz') if r['sid'] in known]
    queue.sort(key=lambda r:r['at'])
    print('待采',len(queue),flush=True)
    def take(r):
        p=FOLDER/f"{r['sid']}.gz"
        if p.exists():return next(read(p))
        try:z=capture(r)
        except (ValueError,TypeError,KeyError) as e:z=dict(sid=r['sid'],issue=str(e)[:48])
        write(p,[z]);return z
    agg=Counter()
    with ThreadPoolExecutor(4) as pool:
        done=[]
        for i,z in enumerate(pool.map(take,queue),1):
            if 'issue' in z:agg[z['issue']]+=1
            else:
                done.append(z); agg['完整']=len(done);agg['有交易']+=int(bool(z['fills']));agg['3笔及以上']+=int(len(z['fills'])>=3);agg['笔数']+=len(z['fills'])
            if i in (10,50,len(queue)) or i%250==0:print(i,agg,flush=True)
    write(L/'午前市场成交.gz',done)
    save(L/'市场覆盖.json',dict(agg))
if __name__=='__main__':make()
