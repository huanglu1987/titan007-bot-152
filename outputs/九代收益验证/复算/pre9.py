"""共同输入协议。只有报价和成交时间早于截止才可进入模型。"""
from design9 import *
import signals8, live7
from bisect import bisect_right
from functools import lru_cache

def seal_inputs():
    s=json.loads((J/'检验方案.json').read_text())
    assert s['sample']==digest(J/'清单锁定.json') and s['code']==digest(J/'复算/design9.py')
    assert s['primary']==KEY9 and s['alternate']==ALT9
    return s

@lru_cache(None)
def pools9(extra):
    sources=[B/'先前首发伤停.gz',L/'先前首发伤停.gz',A/'先前首发伤停.gz']
    if extra:sources.append(I/'先前首发伤停.gz')
    info={};hist=defaultdict(list)
    for path in sources:
        for z in read(path):
            assert z['sid'] not in info
            info[z['sid']]=z
            for side in ('home','away'):
                team=z['data'][side]
                if len(set(team['xi']))==11:
                    hist[z['lg'],z[side]].append((hour(z['at']),z['sid'],team))
    for a in hist.values():a.sort()
    return info,hist

def players9(rows,context):
    # 对当前首发的训练只提供给前瞻的研究对照。历史检验始终不取当前首发与伤停。
    info,hist=pools9(context!='train')
    use_live=context=='real'
    now=np.zeros((len(rows),2,12));before=np.zeros_like(now)
    for i,r in enumerate(rows):
        if context=='train':
            z=info.get(r['sid']);line=z['data'] if z else {}
            if z:assert all(r[k]==z[k] for k in ('at','lg','home','away'))
        else:line=r.get('line',{}) if use_live else {}
        for h,side in enumerate(('home','away')):
            t=hour(r['at']);seq=hist[r['lg'],r[side]]
            j=bisect_right(seq,(t-32,10**12))
            a=[v for v in seq[max(j-7,0):j] if v[0]>=t-160*24]
            if a and t-a[-1][0]>45*24:a=[]
            assert all(sid!=r['sid'] and tm<=t-32 for tm,sid,_ in a)
            before[i,h]=signals8.compare(a[:-1],a[-1][2] if a else None)
            now[i,h]=signals8.compare(a,line.get(side))
    if context=='hold':assert not np.any(now)
    return before,now

def opening9(rows):
    prices=np.array([np.mean([v[:3] for v in r['eu'].values()],0) for r in rows])
    t=np.sort(prices,axis=1)
    fav=np.where(t[:,1]-t[:,0]>1e-10,prices.argmin(1),-1)
    return dict(sid=np.array([r['sid'] for r in rows]),at=np.array([r['at'] for r in rows]),
        days=np.array([r['batch'] for r in rows]),n=np.array([len(v['eu']) for v in rows]),prices=prices,fav=fav)
def source_rows(tag):
    seal_inputs()
    train,hold=plan()
    f=I/('旧训练报价.gz' if tag=='train' else '新组报价.gz')
    rows=list(read(f))
    targets=train if tag=='train' else hold
    assert [(r['sid'],r['at']) for r in rows]==[(r['sid'],r['at']) for r in targets]
    return [v for v in rows if len(v.get('eu',{}))>=5]

def quote_matrix(rows,live=False):
    n=len(rows);k=len(ORDER)
    allop=np.zeros((n,k,3));qc=np.zeros_like(allop);delay=np.zeros_like(allop)
    stamp=np.full((n,k),'',dtype='<U18');late_stamp=np.full((n,k),'',dtype='<U18')
    age=np.zeros((n,k));can=np.zeros(n,bool)
    for j,r in enumerate(rows):
        assert set(r).isdisjoint({'hg','ag','y','score','target','result'})
        assert len(r['eu'])>=5 and valid_euro(r)==r['eu']
        end=clock_at(r['at'])-900 if not live else datetime.fromisoformat(r['eu_fetched']).timestamp()
        assert end<clock_at(r['at'])
        can[j]=end>clock_at(r['batch']+' 12:00') if not live else True
        for code,raw in r['eu'].items():
            col=ORDER.index(code)
            assert raw[3]<r['batch']+' 12:00'
            allop[j,col]=raw[:3]
            if not can[j]:continue
            q=r.get('pre',{}).get(code)
            if not q:continue
            delta=(end-clock_at(q[3]))/60.
            assert q[3]>=raw[3] and (delta>=0 if live else delta>0)
            if delta>60 or not 1.<=sum(1/u for u in q[:3])<=1.16:continue
            qc[j,col]=q[:3];age[j,col]=delta;stamp[j,col]=q[3]
            later=r.get('delay',{}).get(code)
            if later:
                assert not live and q[3]<=later[3] and clock_at(later[3])<end+300
                delay[j,col]=later[:3];late_stamp[j,col]=later[3]
    return dict(book=qc,opening=allop,qtime=stamp,age=age,eligible=can,delay=delay,dtime=late_stamp)
def tech_table():
    sources=list(read(D/'技术全期.gz'))+list(read(L/'补充技术.gz'))
    lookup={r['sid']:r.get('data',r) for r in sources};tr=[]
    for r in read(HISTORY):
        if r['sid'] not in lookup:continue
        tr.append(({k:r[k] for k in ('lg','at','home','away','sid')},lookup[r['sid']]))
    assert len(tr)==len(lookup)
    tr.sort(key=lambda p:p[0]['at'])
    write(I/'技术历史.gz',tr)
def prepare9(rows,tag):
    assert tag in ('train','hold','real')
    assert len(rows)==len({v['sid'] for v in rows}) and all(r['at']<=z['at'] for r,z in zip(rows,rows[1:]))
    d=opening9(rows)|quote_matrix(rows,tag=='real')
    d['former'],d['actual']=players9(rows,tag)
    d['tech'],d['tt']=lagged(rows,list(read(I/'技术历史.gz')),tech,recent_tech,195)
    assert np.all(d['tt']<=np.asarray([hour(v['at'])-32 for v in rows])[:,None])
    if tag!='real':
        money={v['sid']:v for v in read(A/'临场成交.gz' if tag=='train' else I/'新组成交.gz')}
        d['fund']=np.asarray([flow(r,money.get(r['sid'])) if d['eligible'][i] else np.zeros(17) for i,r in enumerate(rows)])
        d['health']=keyplayers(rows)
    else:
        d['fund']=np.asarray([flow(r,r.get('money'),True) for r in rows])
        d['health']=np.zeros((len(rows),2,12))
    return d
def archive9(tag):
    rows=source_rows(tag);d=prepare9(rows,tag)
    assert min(d['n'])>=5
    np.savez_compressed(I/(tag+'.npz'),**d)
    print(tag,len(rows),np.bincount(bands(d)),np.sum((d['former'][:,:,4]>0).all(1)),np.sum(d['fund'][:,1]>=3))
def get9(tag):
    with np.load(I/(tag+'.npz')) as t:return dict(t)
def history9():
    tech_table()
    for tag in ['train']:
        archive9(tag)
if __name__=='__main__':
    {'tech':tech_table,'train':lambda:archive9('train'),'hold':lambda:archive9('hold')}[sys.argv[1]]()
