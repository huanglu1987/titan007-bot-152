"""前推调参。只用十月之前并留足32小时的标签。权重及检验选择先封存，另行计分。"""
from env15 import *
import result15 as a
import profit15 as b

def splits(at):
    for start,end in zip(DEV,DEV[1:]):
        tr=at<cutoff(start)
        val=(at>=start)&(at<min(end,cutoff(HOLD)))
        assert max(at[tr])<cutoff(start)
        yield tr,val

def train_result(d,y):
    at=d['at']
    learn=at<cutoff(HOLD)
    dev=learn & (at>=DEV[0])
    y=np.where(learn,y,-1)
    z=a.design(d['p'],d['opening'])
    prior=bot12.first(d['p'])
    candidates=[]
    best=None
    for detail in [False,True]:
        for reg in a.REG:
            pred=d['p'].copy()
            for tr,val in splits(at):
                w=a.fit(z,y,tr,reg,detail)
                zz=subset(z,val)
                pred[val]=a.combine(zz,a.logits(zz,w))
            ll=float(-np.log(a.values(pred[dev],y[dev])).mean())
            candidates.append(dict(reg=reg,detail=detail,loss=ll))
            if best is None or ll<best[0]:
                best=(ll,reg,detail,pred)
    ll,reg,detail,pred=best
    policy=a.learn_policy(z,pred,prior,dev)
    w=a.fit(z,y,learn,reg,detail)
    w.update(policy=policy,last=str(max(at[learn])),n=int(learn.sum()))
    save(WEIGHT/'赛果.json',w)
    res=a.infer(d['p'],d['opening'],w)
    keep=at>=HOLD
    np.savez_compressed(C/'赛果决策.npz',sid=d['sid'][keep],**subset(res,keep))
    devfirst=a.choose(z,pred,policy)
    return dict(n=w['n'],last=w['last'],options=candidates,best=[reg,detail],policy=policy,
        dev_acc=float(np.mean(devfirst[dev]==y[dev])),baseline=float(np.mean(prior[dev]==y[dev])))

def train_profit(tag):
    d,labels=period(tag)
    at=d['at']
    ok=eligible(d['quotes'])
    learn=(at<cutoff(HOLD))&ok
    dev=learn & (at>=DEV[0])
    y=np.where(learn,labels['y'],-1)
    test=at>=HOLD
    scores=[]
    for penalty in b.REG:
        p=np.full((len(at),3),np.nan)
        for tr,val in splits(at):
            use=tr&ok
            model=b.fit(subset(d,use),y[use],penalty)
            p[val]=b.apply(subset(d,val),model)['est']
        q=d['quotes'][dev,0]
        wt=b.prepare(subset(d,dev))[3]*(q<=cash.MAX_PRICE)
        mse=np.average((p[dev]-cash.returns(q,y[dev]))**2,weights=wt)
        scores.append(dict(penalty=penalty,mse=float(mse)))
    choice=min(scores,key=lambda v:v['mse'])['penalty']
    w=b.fit(subset(d,learn),y[learn],choice)
    assert w['last']<cutoff(HOLD)
    save(WEIGHT/(tag+'.json'),w)
    ds=subset(d,test)
    res=b.apply(ds,w)
    raw,pick=cash.allocate(ds,res['score'],cash.SIGNAL_HURDLE,tag)
    assert (pick[~ok[test]]==-1).all()
    np.savez_compressed(C/(tag+'决策.npz'),sid=ds['sid'],raw=raw,pick=pick,**res)
    return dict(n=w['n'],last=w['last'],options=scores,best=choice)

def train():
    if (G/'锁定.json').exists():
        raise FileExistsError('已有封存版本，复算请使用 verify15.py')
    WEIGHT.mkdir(exist_ok=True)
    d,y=load_data()
    rules=dict(version='15.0',time=stamp(),dev=DEV,hold=HOLD,cutoff=cutoff(HOLD),lag=32,
      share=a.SHARE,cap=a.CAP,high=2.4,expert=a.HIGH_WEIGHT,discount=b.DISCOUNT,
      cost=cash.COST,bar=cash.SIGNAL_HURDLE,max_price=cash.MAX_PRICE,
      source=rd(C/'来源.json'),code={name:digest(G/'复算'/name) for name in
          ['env15.py','result15.py','profit15.py','train15.py','inputs15.py']},
      dependencies={str(src.relative_to(O)):digest(src) for src in
          [P/'bot12.py',bot12.WEIGHTS/'锁定.json',F/'复算/returns14.py',F/'复算/shared14.py',
           P/'bot11.py',F/'复算/query14.py',P/'predict.py',P/'model.json']},
      selection='5至9月逐月前推。赛果按多分类对数损失，收益按加权均方误差选参。')
    save(G/'研究方案.json',rules)
    meta={'赛果':train_result(d,y)}
    for tag in TIMES:
        meta[tag]=train_profit(tag)
    save(G/'锁定.json',dict(time=stamp(),plan=digest(G/'研究方案.json'),training=meta,
        weights={k:digest(WEIGHT/(k+'.json')) for k in meta},
        decisions={k:digest(C/(k+'决策.npz')) for k in meta}))
    print(meta)

if __name__=='__main__':
    train()
