"""截止正午、赛前15分钟及回看名单三种时点互相隔离。"""
from ingest8 import *
from signals6 import losses
from cash6 import clock_at
from odds_bands import PRICE_BANDS,PRICE_CUTS,DIST_BANDS,DIST_CUTS
from bisect import bisect_right
from functools import lru_cache

def bands(d):
    return np.digitize(np.round(d['prices'].min(1),10),PRICE_CUTS)
def gaps(d):
    prices=np.sort(d['prices'])
    return np.digitize(np.round(prices[:,1]-prices[:,0],10),DIST_CUTS)

def keyplayers(rows):
    """队内累计分钟前五或进攻参与量前二。至少180分钟或xGI≥1才计为核心。"""
    z=list(read(A/'球员状态.gz'))
    bydate={v['batch']:v for v in z}; prev={}
    for old,new in zip(z,z[1:]):
        gap=(datetime.fromisoformat(new['stamp'])-datetime.fromisoformat(old['stamp'])).total_seconds()/86400
        if 0<gap<10 and (old['batch'][:4],old['batch'][5:7]>='07')==(new['batch'][:4],new['batch'][5:7]>='07'):
            prev[new['batch']]=old
    X=np.zeros((len(rows),2,12))
    for i,r in enumerate(rows):
        k=r['batch'];u=bydate.get(k)
        if r['lg']!='36' or not u:continue
        stamp=datetime.fromisoformat(u['stamp']).timestamp()
        assert 3600<=clock_at(k+' 12:00')-stamp<=40*3600 and stamp<clock_at(r['at'])
        for h,team in enumerate([r['home'],r['away']]):
            if team not in u['teams']:continue
            group=u['teams'][team]
            prior={v[0]:v[1] for v in prev.get(k,{}).get('teams',{}).get(team,[])}
            core=set(a[0] for a in sorted(group,key=lambda q:(-q[2],q[0]))[:5] if a[2]>=180)
            front=set(a[0] for a in sorted(group,key=lambda q:(-q[4],q[0]))[:2] if a[4]>=1)
            core|=front
            if not core:continue
            xm=max(180,sum(a[2] for a in group));xg=max(1.,sum(a[4] for a in group))
            F=X[i,h];F[0]=1;F[1]=len(core)
            for player,status,minutes,starts,xgi,role,chance in group:
                out=status in ('s','i');was=prior.get(player)
                if player not in core:continue
                F[2:]+=np.array([out,out and player in front,out and role==1,minutes*out/xm,xgi*out/xg,
                    was in ('a','d') and out,was in ('s','i') and status=='a',status=='d',
                    (1-(chance if chance is not None else 50)/100)*(status=='d')*xgi/xg,
                    status=='s'])
    return X

@lru_cache(maxsize=1)
def clubs():
    info={}
    pool=defaultdict(list)
    sources=[L/'先前首发伤停.gz',B/'先前首发伤停.gz']
    if (A/'先前首发伤停.gz').exists():sources.append(A/'先前首发伤停.gz')
    for path in sources:
        for r in read(path):
            assert r['sid'] not in info
            info[r['sid']]=r
            for side in ['home','away']:
                v=r['data'][side]
                if len(set(v['xi']))==11:pool[r['lg'],r[side]].append((hour(r['at']),r['sid'],v))
    for v in pool.values():v.sort()
    return info,pool

def compare(past,side):
    """只用以前的比赛定义常规主力，再与该次实际名单比较。"""
    a=np.zeros(12)
    if len(past)<3 or not side:return a
    seq=past[-6:]
    seen=Counter(x for _,_,r in seq for x in set(r['xi']))
    core={p for p,n in seen.items() if 3*n>=2*len(seq)}
    old=seq[-1][2];xi=set(side['xi']);bench=set(side['bench'])-xi
    hurt,sus=losses(side)
    injured={x for x,v in hurt.items() if v==1}
    banned={p for p,why in side['inj'] if p not in xi|bench and re.search('停赛|禁赛|红牌|黄牌',why) and '复出' not in why}
    a[:4]=len(seq),len(core),len(core&(injured|banned)),sum(v for p,v in hurt.items() if p in core)
    if len(xi)!=11:return a
    a[4:]=[1,11-len(set(old['xi'])&xi),len(core-xi),len(core&bench),
           len(core-(xi|bench)) if len(bench)>=5 else 0,
           sum((seen[p]/len(seq))**2 for p in core-xi),
           int(bool(old['formation'] and side['formation'] and old['formation']!=side['formation'])),
           len(xi&set(old['bench']))]
    return a
def line8(rows,live=False):
    info,pool=clubs();data=[];archive=[]
    for r in rows:
        t=hour(r['at'])
        if live:line=r.get('line',{})
        else:
            v=info.get(r['sid'])
            if v:assert all(v[k]==r[k] for k in ('at','lg','home','away'))
            line=v['data'] if v else {}
        old=[];new=[]
        for side in ('home','away'):
            team=pool[r['lg'],r[side]]
            j=bisect_right(team,(t-32,10**12))
            p=[s for s in team[max(0,j-8):j] if s[0]>=t-160*24]
            if p and t-p[-1][0]>45*24:p=[]
            assert all(v[0]<=t-32 and v[1]!=r['sid'] for v in p)
            old.append(compare(p[:-1],p[-1][2] if p else None))
            new.append(compare(p,line.get(side)))
        data.append(old);archive.append(new)
    return np.asarray(data),np.asarray(archive)
def flow(r,z,live=False):
    a=np.zeros(17)
    if not z:return a
    t=z['end']; assert z['sid']==r['sid'] and t<clock_at(r['at'])
    if not live:assert t==clock_at(r['at'])-900 and z['start']==t-86400
    seq=[q for q in z['fills'] if t-86400<=q[0]<t and q[3]>=50]
    if not live:assert len(seq)==len(z['fills'])
    a[0]=1
    if not seq:return a
    dates,k,d,v=np.asarray(seq).T
    assert np.isin(k,[0,1,2]).all() and np.isin(d,[-1,1]).all()
    recent=dates>=t-2*3600
    def agg(mask):
        q=np.sqrt(v[mask].clip(max=10000))
        return np.bincount(k[mask].astype(int),d[mask]*q,minlength=3)/(80+q.sum())
    early=agg(~recent);late=agg(recent)
    return np.r_[1,len(seq),v.sum(),(~recent).sum(),recent.sum(),agg(dates<t),late,late-early,
                 np.bincount(k.astype(int),d*v,minlength=3)/(500+v.sum())]

def prepare_extra():
    rows=list(read(A/'新抽入选.gz'))
    with np.load(A/'新抽基础.npz') as f:d=dict(f)
    np.testing.assert_array_equal(d['sid'],[r['sid'] for r in rows])
    techs=with_ids(list(read(D/'技术全期.gz'))+list(read(L/'补充技术.gz')))
    d['att'],d['techtime']=lagged(rows,techs,tech,recent_tech,195)
    fpl={r['batch']:r for r in read(L/'午前英超出勤.gz')}
    d['fpl']=np.asarray([snapshots(r,fpl) for r in rows])
    d['changes']=matched(rows)
    d['role']=role_history(rows)
    past,_,_=sources7()
    d['xi'],d['xitime']=lagged(rows,past,squad,recent_squad,160)
    funds={r['sid']:r for r in read(A/'午前成交.gz')}
    d['cash']=np.asarray([cash7(r,funds) for r in rows])
    d['small']=np.array([r['sid'] in funds for r in rows])
    d['group']=np.array(['八代新抽']*len(rows))
    original=load7()
    assert set(original)<=set(d)
    np.savez_compressed(A/'新增特征.npz',**{k:d[k] for k in original})
    print('补充特征',len(rows),flush=True)
def join():
    a=load7()
    old=list(read(B/'赛前字段.gz'))
    with np.load(A/'新增特征.npz') as f:b=dict(f)
    fresh=list(read(A/'新抽入选.gz'))
    keep=['sid','at','lg','league','home','away','eu','ah','ou','snapshot','batch']
    rows=[{k:r[k] for k in keep} for r in old+fresh]
    idx=np.array(sorted(range(len(rows)),key=lambda i:(rows[i]['at'],rows[i]['sid'])))
    rows=[rows[i] for i in idx]
    x={k:np.concatenate([a[k],b[k]])[idx] for k in a}
    assert len(set(x['sid']))==len(rows) and (x['n']>=5).all()
    np.testing.assert_array_equal(x['sid'],[r['sid'] for r in rows])
    np.testing.assert_array_equal(x['n'],[len(r['eu']) for r in rows])
    np.testing.assert_allclose(x['prices'],[np.mean([q[:3] for q in r['eu'].values()],axis=0) for r in rows],atol=1e-9)
    assert all(v[3]<r['batch']+' 12:00'<=r['at'] for r in rows for k in ['eu','snapshot'] for v in r[k].values())
    extra={'core':keyplayers(rows)}
    extra['prevxi'],extra['retro']=line8(rows)
    np.savez_compressed(A/'阵容分档.npz',sid=x['sid'],idx=idx,**extra)
    write(A/'无比分字段.gz',rows)
    print('已组合',len(rows),'拟检验',sum(x['at']>=TEST),flush=True)
def load8():
    a=load7()
    with np.load(A/'新增特征.npz') as f, np.load(A/'阵容分档.npz') as g:
        x={k:np.concatenate([a[k],f[k]])[g['idx']] for k in a}
        np.testing.assert_array_equal(g['sid'],x['sid'])
        return x|{k:g[k] for k in ['core','prevxi','retro']}
if __name__=='__main__':
    for op in sys.argv[1:]:{'extra':prepare_extra,'join':join}[op]()

def with_late(x,rows):
    trades={v['sid']:v for v in read(A/'临场成交.gz')}
    np.testing.assert_array_equal(x['sid'],[r['sid'] for r in rows])
    return x|{'near':np.asarray([flow(r,trades.get(r['sid'])) if clock_at(r['at'])-900>clock_at(r['batch']+' 12:00') else np.zeros(17) for r in rows])}
