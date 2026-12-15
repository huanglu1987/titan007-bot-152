"""变价后再做一次独立核价。现价相对过半数同业有正差，且同业对该项的去水概率没有下降。"""
from live152 import *

def select(ds,est,prior=()):
    peer=ds['quotes'][:,1:]
    start=ds['opening'][:,1:]
    ok=valid(peer)&valid(start)
    def prob(q):
        inv=1./np.where(ok[:,:,None],q,1.)
        return inv/inv.sum(2,keepdims=True)
    now,oldp=prob(peer),prob(start)
    unit=1+(ds['quotes'][:,0]-1.)*(1-cash.COST)
    confirm=((now*unit[:,None]>1)&ok[:,:,None]).sum(1)
    strength=((now>=oldp)&ok[:,:,None]).sum(1)
    count=ok.sum(1)[:,None]
    allow=(2*confirm>count)&(2*strength>=count)&(count>=3)
    filtered={**est,'score':np.where(allow,est['score'],np.nan)}
    # 沿用选价和联赛限额。对赔率方差使用平方根缩量，并限制单场税前净赢不超过2。
    rule=params()['B']['rule']
    res=risk.select(ds,filtered,rule,'临场',prior)
    ix=res['pick']>=0
    odds=ds['quotes'][ix,0,res['pick'][ix]]-1.
    res['amount'][ix]=np.minimum(1.,1./np.sqrt(odds))
    assert np.all(res['amount'][ix]*odds<=2.+1e-10)
    return res

def check():
    v=rd(R/'交叉复核锁定.json')
    if digest(Path(__file__))!=v['source'] or digest(R/'研究锁定.json')!=v['model']:
        raise ValueError('核价试验校验失败')

def test():
    ds,lab=period('临场')
    at=ds['at']
    ok=eligible(ds['quotes'])
    before=at<cutoff(HOLD)
    dev=before&(at>=DEV[0])
    ref=prev.load_models()['临场']
    score={k:np.full((len(at),3),np.nan) for k in ('score','se','est')}
    for tr,va in splits(at):
        m=tr&ok
        w=income.fit(subset(ds,m),lab['y'][m],ref['penalty'])
        out=income.apply(subset(ds,va),w)
        for k in out:
            score[k][va]=out[k]
    d=subset(ds,dev)
    s=select(d,subset(score,dev))
    stats={'开发':risk.account(d,lab['y'][dev],s,[k[:7] for k in DEV[:-1]],ci=True)[0]}
    h=at>=HOLD
    d=subset(ds,h)
    s=select(d,income.apply(d,ref))
    stats['复用期'],gain=risk.account(d,lab['y'][h],s,MONTHS,ci=True)
    stats['延后']=risk.account(d,lab['y'][h],s,MONTHS,delay=lab['delay'][h])[0]
    stats['成本5']=risk.account(d,lab['y'][h],s,MONTHS,fee=.05)[0]
    writecsv(R/'交叉复核流水.csv',['比赛ID','开球','模拟方向','价格','模拟投入','结果','净收益'],
        ([d['sid'][i],d['at'][i],LABELS[s['pick'][i]],d['quotes'][i,0,s['pick'][i]],s['amount'][i],LABELS[lab['y'][h][i]],gain[i]]
          for i in np.flatnonzero(s['pick']>=0)))
    save(R/'交叉复核检验.json',stats)
    print(stats['开发'],stats['复用期'])
if __name__=='__main__':
    if not (R/'交叉复核锁定.json').exists():
        save(R/'交叉复核锁定.json',dict(time=datetime.now(ZONE).isoformat(),source=digest(Path(__file__)),model=digest(R/'研究锁定.json')))
    check()
    test()
