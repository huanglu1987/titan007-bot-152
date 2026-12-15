"""独立的机会评分。相同开球时点排序，资金只做模拟，单场净赢额封顶。"""
from env152 import *

def select(d,est,rule,tag='临场',prior=()):
    price=d['quotes'][:,0]
    score=b.adjusted(d,est,rule['mode'])
    ok=eligible(d['quotes'])[:,None]&(price<=rule['limit'])
    score=np.where(ok,score,np.nan)
    raw=cash.choose(price,score,rule['bar'])
    pick=raw.copy()
    idx=np.flatnonzero(raw>=0)
    # 已经封存的选择占用当日额度。不同采集批次之间不能回头替换。
    used=Counter(day for day,lg in prior)
    leagues=set(prior)
    seq=d['at'] if tag=='临场' else d['day']
    order=np.lexsort([d['sid'][idx],-score[idx,raw[idx]],seq[idx]])
    amount=np.zeros(len(raw))
    for i in idx[order]:
        day=str(d['day'][i])
        key=(day,str(d['lg'][i]))
        if used[day]>=3 or key in leagues:
            pick[i]=-1
            continue
        used[day]+=1
        leagues.add(key)
        amount[i]=min(1.,rule['cap']/(price[i,pick[i]]-1.))
    return dict(raw=raw,pick=pick,amount=amount,score=score)

def ratio(num,den):
    return float(num/den) if den else None

def performance(day,at,net,w,months,ci=False):
    ix=w>0
    day,at,net,w=[np.array(x)[ix] for x in (day,at,net,w)]
    if not len(w):
        return dict(n=0,net=0.,units=0.,roi=None,dd=None,dd100=None)
    def rr(k):
        return ratio(net[k].sum(),w[k].sum())
    order=np.argsort(-net,kind='stable')
    eq=np.r_[0,score14.daily(day,net).cumsum()]
    dd=float((np.maximum.accumulate(eq)-eq).max())
    groups=[np.char.startswith(at,m) for m in months]
    per=[float(net[m].sum()) for m in groups]
    assert abs(sum(per)-net.sum())<1e-6
    best=int(np.argmax(per))
    wins=net.clip(min=0)
    mass=[float(wins[m].sum()) for m in groups]
    out=dict(n=len(w),days=len(set(day)),right=int(sum(net>0)),units=float(w.sum()),net=float(net.sum()),
        roi=rr(slice(None)),dd=dd,dd100=100*dd/float(w.sum()),per=per,months=months,
        counts=[int(m.sum()) for m in groups],positive=sum(i>1e-9 for i in per),
        peak_win=float(wins.max()),top3_share=ratio(wins[order[:3]].sum(),wins.sum()),
        max_month_share=ratio(max(mass),wins.sum()),best_month=months[best],without_best=rr(~groups[best]),
        drop1=rr(order[1:]),drop3=rr(order[3:]),drop5=rr(order[5:]),
        drop_both=rr(order[~groups[best][order]][3:]))
    if ci and len(set(day))>1:
        out['interval']=scoring.interval(day,net,w)
    return out

def account(d,y,selected,months,delay=None,fee=.02,ci=False):
    pick,w=selected['pick'],selected['amount']
    price=d['quotes'][:,0] if delay is None else delay
    if not np.isin(y[pick>=0],[0,1,2]).all():
        raise ValueError('未完赛')
    valid_q=(price>1.).all(1)
    gain=score14.pnl(np.where(valid_q,pick,-1),price,y,fee)*w
    out=performance(d['day'],d['at'],gain,w*valid_q,months,ci)
    return out,gain

def train():
    d,out=period('临场')
    at=d['at']
    y=np.where(at<cutoff(HOLD),out['y'],-1)
    dev=(at>=DEV[0])&(at<cutoff(HOLD))
    ok=eligible(d['quotes'])
    score={k:np.full((len(y),3),np.nan) for k in ('est','se','score')}
    for tr,va in splits(at):
        use=tr&ok
        model=income.fit(subset(d,use),y[use],prev.load_models()['临场']['penalty'])
        pred=income.apply(subset(d,va),model)
        for k in pred:
            score[k][va]=pred[k]
    ds,est=subset(d,dev),subset(score,dev)
    grid=[]
    for mode in ['交叉','分歧','复核']:
        for limit in [4.,5.,6.]:
            for bar in [.005,.015,.03]:
                rule=dict(mode=mode,limit=limit,bar=bar,cap=1.)
                trial=select(ds,est,rule)
                stat=account(ds,y[dev],trial,[m[:7] for m in DEV[:-1]])[0]
                if stat['n']<50 or min(stat['counts'])<1:
                    continue
                # 以同样累计模拟投入比较，惩罚依靠单月、头部三场及回撤的方案。
                objective=.2*stat['roi']+.5*stat['without_best']+.3*stat['drop3']-.5*stat['dd100']/100
                grid.append(dict(rule=rule,stats=stat,objective=objective))
    if not grid:
        raise ValueError('开发期无可比较规则')
    best=max(grid,key=lambda u:u['objective'])
    return dict(rule=best['rule'],best=best,grid=grid)

def oldrule(tag):
    k=load151()[tag]
    return dict(mode=k['mode'],limit=k['limit'],bar=cash.SIGNAL_HURDLE,cap=10.)
