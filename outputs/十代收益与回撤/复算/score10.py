"""离线评分。在逐场重新推演和校验锁定指纹之后才能读取本轮留出样本比分。"""
from freeze10 import *
from evaluate6 import results
from evaluate import stats
from functools import lru_cache
import math
def ratio(a,b):return float(a/b) if b else None

def interval(w):
    good=w[np.isfinite(w)]
    return [float(q) for q in np.quantile(good,[.025,.975])] if len(good) else None
def norm(p,a):return np.divide(p,a,out=np.full_like(p,np.nan),where=a>1.e-8)
def equity(x):
    path=np.r_[0.,np.cumsum(x)]
    gaps=np.maximum.accumulate(path)-path
    bottom=int(gaps.argmax())
    peak=int(path[:bottom+1].argmax())
    return float(gaps[bottom]),peak,bottom,path[1:]

@lru_cache(3)
def blocks10(m):
    rng=np.random.default_rng(20261213)
    # 循环移动块，按同一组日索引抽取所有方案，保留同日和相邻日的波动。
    starts=rng.integers(0,m,(20000,(m+6)//7))
    v=((starts[:,:,None]+np.arange(7))%m).reshape(len(starts),-1)[:,:m]
    return np.asarray([np.bincount(p,minlength=m) for p in v],dtype=float)
def daytable(days,amt,net):
    dates=np.arange(np.datetime64(min(days)),np.datetime64(max(days))+np.timedelta64(1,'D'))
    labels=dates.astype(str)
    k=np.searchsorted(labels,days)
    assert (labels[k]==days).all()
    return labels,np.bincount(k,weights=amt,minlength=len(labels)),np.bincount(k,weights=net,minlength=len(labels))
def individual(s,y,k):
    a=s['stakes'][:,list(KEYS10).index(k)]
    chosen=a>0
    win=s['sel']==y
    price=s['price'];late=s['delay']
    def gain(odds,cost):return a*np.where(win,(odds-1.)*(1.-cost),-1.)
    return dict(a=a,net=gain(price,.02),gross=gain(price,0.),hit=chosen&win,chosen=chosen,
        tight=gain(price,.05),valid=chosen&(late>1.),second=gain(late,.02)*(late>1.))
def metrics(d,s,v,mask,boot=False):
    a=v['a']*mask
    take=a>0;n=int(take.sum());total=float(a.sum())
    active=v['valid']&take
    net=v['net']*mask;t=float(net.sum())
    dates,ds,vv=daytable(d['days'],a,net)
    md,start,low,path=equity(vv)
    same=float(a[active].sum());late=float(v['second'][active].sum());earlier=float(net[active].sum())
    expected=float((s['ev']*a).sum())
    extra={}
    if boot and n:
        b=blocks10(len(dates))
        pathb=norm(b@vv,b@ds)
        extra=dict(ci=interval(pathb),reprice_ci=interval(norm(b@daytable(d['days'],a*active,v['second']*mask)[2],b@daytable(d['days'],a*active,net)[1])))
    return dict(n=n,stake=total,hit=int(v['hit'][take].sum()),winrate=ratio(v['hit'][take].sum(),n),
     active_days=int((ds>0).sum()),green=int((vv>1.e-7).sum()),expected=ratio(expected,total),net=t,roi=ratio(t,total),gross=ratio(v['gross'][take].sum(),total),
     dd=md if n else None,dd100=ratio(md*100,total),peak=str(dates[start-1]) if start else '期初',low=str(dates[low-1]) if low else '期初',
     post_n=int(active.sum()),missing=int(n-active.sum()),before=ratio(earlier,same),after=ratio(late,same),after_net=late,
     price_only=ratio(late-earlier,same),worst=ratio(late-(total-same),total),severe=ratio(v['tight'][take].sum(),total),
     minus_best_day=t-float(vv.max(initial=0.)),minus_max=t-float(net.max(initial=0.)),stake_max=float(ds.max(initial=0.)),**extra)
def paired10(d,port,one,two):
    a,b=port[one],port[two]
    dates,x,y=daytable(d['days'],a['a'],a['net'])
    _,u,v=daytable(d['days'],b['a'],b['net'])
    if not x.sum() or not u.sum():return {}
    w=blocks10(len(dates));p=norm(w@y,w@x);q=norm(w@v,w@u)
    return dict(diff=ratio(y.sum(),x.sum())-ratio(v.sum(),u.sum()),ci=interval(p-q),net_delta=float(y.sum()-v.sum()),
     delta_per_calendar_day=ratio(y.sum()-v.sum(),len(dates)),paired_days=len(dates),turnover_ratio=ratio(x.sum(),u.sum()),
     scaled_dd=float(equity(y)[0]*u.sum()/x.sum()),ref_dd=equity(v)[0])
def all_scores(d,s,y):
    assert d['n'].min()>=5 and len(set(d['sid']))==len(y)
    all0=np.ones(len(y),bool);b=bands(d)
    candidate=KEYS10.keys();info={};port={}
    for k in candidate:
        v=port[k]=individual(s,y,k)
        assert (s['sel'][v['chosen']]>=0).all() and (s['peer'][v['chosen']]>=3).all()
        info[k]=metrics(d,s,v,all0,True)
    pair={k:paired10(d,port,k,'base') for k in candidate if k!='base'}
    pair['risk-vs-trim']=paired10(d,port,'risk','trim')
    def cohort(mask):
        if not mask.any():return {}
        res={'matches':int(mask.sum()),'available':int((mask&s['available']).sum())}
        for k in ['base','trim','risk','cal']:res[k]=metrics(d,s,port[k],mask)
        return res
    months=np.array([s0[:7] for s0 in d['days']])
    groups={m:cohort(months==m) for m in sorted(set(months))}
    segments={'5月下旬至7月':months<'2026-08','8月至9月':(months>='2026-08')&(months<'2026-10'),'10月至12月中旬':months>='2026-10'}
    seg={key:cohort(v) for key,v in segments.items()}
    ix,f,u,good=view(d)
    views={'曾有其他赛前字段':d['in_archive'],'此前八代字段表未纳入':~d['in_archive'],
      '最近两小时有成交':(d['fund'][:,1]>=3)&(d['fund'][:,4]>0),'至少30笔':d['fund'][:,1]>=30,
      '首选同方向':s['sel']==s['first'],'选平':s['sel']==1,'选择低赔球队':good&(s['sel']==f),'选择低赔球队对手':good&(s['sel']==u)}
    byband={k:cohort(b==j) for j,k in enumerate(PRICE_BANDS)}
    byscope={k:cohort(v) for k,v in views.items()}
    best=info['risk'];delta=pair['risk'];base=info['base']
    checks={'收益下限高于零':bool(best.get('ci') and best['ci'][0]>0),
            '收益率差下限高于零':bool(delta.get('ci') and delta['ci'][0]>0),
            '同投入回撤更低':bool(delta and delta['scaled_dd']<delta['ref_dd']),
            '三个时段均盈利':all(t and t['risk']['net']>0 for t in seg.values()),
            '同方向复价盈利':bool(best['after'] is not None and best['after']>0)}
    forecast=stats(y,d['fav'],s['prob'],s['first'],d['prices'].argmin(1))
    return dict(n=len(y),start=str(min(d['at'])),last=str(max(d['at'])),reference_ready=int(s['available'].sum()),
         priced=int((d['book'][:,ORDER.index(KEY9),0]>1).sum()),cash=int(d['fund'][:,1].sum()),some_fill=int((d['fund'][:,1]>0).sum()),
         enough=int((d['fund'][:,1]>=3).sum()),both=int(((d['fund'][:,1]>=3)&s['available']).sum()),
         report=info,comparison=pair,monthly=groups,segments=seg,bands=byband,subsets=byscope,criteria=checks,forecast=forecast,passed=all(checks.values()))
def output10(folder,rows,d,s,y,res):
    ranked=np.lexsort((d['sid'],d['at']))
    gain={k:individual(s,y,k) for k in KEYS10}
    def lab(v):return LABELS[v] if v>=0 else ''
    def table():
        for j in ranked:
            r=rows[j];sel=s['sel'][j];m=sel>=0
            line=[r['sid'],r['at'],d['days'][j],r['league'],r['home'],r['away'],d['n'][j],int(d['fund'][j,1]),int(d['fund'][j,4]),
             PRICE_BANDS[bands_d[j]],lab(d['fav'][j]),int(d['in_archive'][j]),*s['prob'][j],lab(s['first'][j]),s['peer'][j],int(s['available'][j]),
             lab(sel),s['quote'][j],s['price'][j] if m else None,s['ev'][j] if m else None,
             d['dtime'][j,ORDER.index(KEY9)] if m else None,s['delay'][j] if m and s['delay'][j]>1 else None,lab(y[j])]
            for k in KEYS10:
                x=gain[k]
                line+=[x['a'][j],x['net'][j] if x['a'][j] else None,x['second'][j] if x['valid'][j] else None]
            yield line
    bands_d=bands(d)
    headers=['比赛号','开球','午报日','赛事','主队','客队','初赔公司数','成交笔数','末两小时笔数','初赔档','初赔最低','曾入八代字段表','主胜概率','平局概率','客胜概率',
      '原首选','对照公司数','参考报价可用','模拟原方向','报价时间','报价','估计净收益率','复价时点','复价','实际结果']
    for k in KEYS10:headers+=[k+'模拟量',k+'净额',k+'复价净额']
    to_csv(folder/'扩展逐场.csv',headers,table())
    def history():
        for k,x in gain.items():
            dates,a,net=daytable(d['days'],x['a'],x['net'])
            peak=0
            for day,stake,delta,total in zip(dates,a,net,np.cumsum(net)):
                peak=max(peak,total)
                yield [k,day,stake,delta,total,peak-total]
    to_csv(folder/'按日盈亏.csv',['规则','午报日','模拟量','净额','累计净额','回撤'],history())
    to_csv(folder/'方案汇总.csv',['规则','方案','笔数','模拟量','命中','净额','净收益率','下限','上限','日末最大回撤','每100投入回撤','同批复价前','复价后','缺价全亏'],
           ([k,KEYS10[k],v['n'],v['stake'],v['hit'],v['net'],v['roi'],*v.get('ci',[None,None]),v['dd'],v['dd100'],v['before'],v['after'],v['worst']] for k,v in res['report'].items()))
def grade10(folder=K):
    a,d,s=unseal10();rows,_,_=inputs10()
    assert [v['sid'] for v in rows]==d['sid'].tolist()
    scores,y=results(rows)
    v=all_scores(d,s,y)
    v.update(lock=digest(K/'扩展决策锁定.json'),leagues=len({z['lg'] for z in rows}))
    output10(folder,rows,d,s,y,v)
    commit10(folder/'扩展检验.json',v)
    print('扩展检验',len(y),v['criteria'],flush=True)
    for key,r in v['report'].items():print(key,r['n'],r['stake'],r['net'],r['roi'],r['dd'],r.get('ci'))
def development10():
    from dev10 import old10
    d,g,p,y=old10()
    d['in_archive']=~g
    d0=locked10();s=frozen_outputs(d,d0)
    assert np.array_equal(p['sel'],s['sel'])
    v=all_scores(d,s,y)
    frozen=rd(K/'方案与权重锁定.json')
    for key,r in frozen['development'].items():
        for attr in ('n','stake','net','roi'):
            name=attr if attr!='stake' else 'volume'
            assert abs(v['report'][key][attr]-r[name])<1.e-6
    v['description']='开发组。已知结果且用于确定门槛，不参加新增组主检验。'
    commit10(K/'开发复核.json',v)
    print('开发组核对',v['n'],[v['report'][k]['dd'] for k in ('base','trim','risk')])
if __name__=='__main__':{'dev':development10,'grade':grade10}[sys.argv[1]]()
