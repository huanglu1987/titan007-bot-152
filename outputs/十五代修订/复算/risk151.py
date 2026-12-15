"""独立机会试验。限价、同业稳健估值及报价分歧，方向不读取赛果模型。"""
from env151 import *

def adjusted(d,est,mode):
    q=d['quotes']
    ok=eligible(q)
    score=est['score'].copy()
    if mode=='基础' or not ok.any():
        return score
    peer=q[ok,1:]
    has=valid(peer)
    inv=np.divide(1.,peer,out=np.zeros_like(peer),where=has[:,:,None])
    p=inv/np.where(has,inv.sum(2),1.)[:,:,None]
    # 参考值只用其它公司，取三项去水概率的中位数，再归一化。
    padded=np.where(has[:,:,None],p,np.nan)
    med=np.nanmedian(padded,axis=1)
    med/=med.sum(1,keepdims=True)
    odds=q[ok,0]
    unit=1+(odds-1)*(1-cash.COST)
    robust=med*unit-1
    spread=np.nanmedian(abs(padded-med[:,None]),axis=1)*unit
    err=est['se'][ok]
    if mode=='交叉':
        value=np.minimum(score[ok],.5*(score[ok]+robust))
    elif mode=='分歧':
        value=score[ok]-.35*spread-.25*err
    elif mode=='复核':
        value=np.minimum(score[ok],robust)-.25*spread
    else:
        raise ValueError(mode)
    score[ok]=value
    return score

def pick(d,est,tag,mode,limit):
    score=adjusted(d,est,mode)
    price=d['quotes'][:,0]
    allow=(price<=limit)&eligible(d['quotes'])[:,None]
    mask=np.where(allow,score,np.nan)
    raw,selection=cash.allocate(d,mask,cash.SIGNAL_HURDLE,tag)
    return dict(raw=raw,pick=selection,score=score,est=est['est'])

def summary(d,y,chosen,months):
    idx=np.flatnonzero(chosen>=0)
    q=d['quotes'][:,0]
    assert np.isin(y[idx],[0,1,2]).all()
    pnl=score14.pnl(chosen,q,y)
    net=pnl[idx]
    eq=np.r_[0,score14.daily(d['day'],pnl).cumsum()]
    drawdown=float((np.maximum.accumulate(eq)-eq).max())
    buckets=[np.char.startswith(d['at'],mo) for mo in months]
    per=[float(pnl[k].sum()) for k in buckets]
    n=[int(sum(k&(chosen>=0))) for k in buckets]
    best=int(np.argmax(per))
    exc=sum(per)-per[best]
    ratio=lambda a,b:float(a/b) if b else None
    total=len(idx)
    score=(.5*net.sum()+.5*exc-.5*drawdown)/(total+50)
    return dict(n=total,right=int(sum(y[idx]==chosen[idx])),net=float(net.sum()),roi=ratio(net.sum(),total),
        dd=drawdown,per=per,counts=n,positive=sum(v>0 for v in per),ex_best=float(exc),
        without_best=ratio(exc,total-n[best]),objective=float(score))

def fit_profit(tag):
    full,labels=period(tag)
    at=full['at']
    dev=(at>=DEV[0])&(at<cutoff(HOLD))
    eligible_q=eligible(full['quotes'])
    y=np.where(at<cutoff(HOLD),labels['y'],-1)
    ref=prev.load_models()[tag]
    scores={k:np.full((len(at),3),np.nan) for k in ('est','se','score')}
    for tr,va in splits(at):
        tr=tr&eligible_q
        model=income.fit(subset(full,tr),y[tr],ref['penalty'])
        out=income.apply(subset(full,va),model)
        for k in scores:
            scores[k][va]=out[k]
    d=subset(full,dev)
    est=subset(scores,dev)
    grid=[]
    for mode in ['基础','交叉','分歧','复核']:
        for limit in [8.,6.,4.]:
            chosen=pick(d,est,tag,mode,limit)['pick']
            stats=summary(d,y[dev],chosen,[v[:7] for v in DEV[:-1]])
            grid.append(dict(mode=mode,limit=limit,**stats))
    # 开发期至少50场才比较候选，数据稀少时只保留事先指定的观察组。
    possible=[v for v in grid if v['n']>=50 and min(v['counts'])>0 and v['limit']<=6]
    winner=max(possible,key=lambda v:v['objective']) if possible else next(v for v in grid if v['mode']=='交叉' and v['limit']==6.)
    approved=bool(possible and winner['positive']>=3 and winner['ex_best']>0)
    return dict(grid=grid,mode=winner['mode'],limit=winner['limit'],dev=winner,
                supported=approved,model='15.0-'+tag)
