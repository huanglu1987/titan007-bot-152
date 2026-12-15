"""额外探索。只用开发期判断改选的最大概率差，和分档成本的收缩幅度。"""
from env151 import *
import outcome151 as a

def select(z,p,policy,rule):
    # 此处只动决策顺序，原概率保留。
    raw=a.decision_score(z,p,policy['form'])
    coeff=a.basis(z['low'])@np.asarray(policy['coefficients'])
    adj=coeff.copy()
    adj[:,0]+=rule['bonus']
    adj[:,1]*=rule['shrink']
    score=raw+np.einsum('ijk,ik->ij',base.biases(z),adj)
    allowed=(p.max(1)[:,None]-p)<=rule['gap']
    return np.where(allowed,score,-np.inf).argmax(1)

def rank_dev(z,p,first,y):
    valid=z['unique']
    low=(z['low']>=1.5)&(z['low']<1.80)&valid
    targeted=(first==1)
    loss=(y==z['loss'])&z['team']
    return dict(acc=float((first==y).mean()),follow=float((first[valid]==z['f'][valid]).mean()),
        band=float((first[low]==z['f'][low]).mean()),prec=float((y[targeted]==1).mean()),
        draws=int(targeted.sum()),recall=float(targeted[y==1].mean()),
        upset=float((first[loss]==y[loss]).mean()))

def rebuild():
    cfg=load151()['A']
    oldmodel=prev.load_models()['赛果']
    d,y,x=joined()
    z=base.design(d['p'],d['opening'])
    oof=d['p'].copy()
    ref=d['p'].copy()
    y[d['at']>=cutoff(HOLD)]=-1
    for tr,va in splits(d['at']):
        oldfit=base.fit(z,y,tr,oldmodel['reg'],oldmodel['detail'])
        heads=a.fit(z,x,y,tr,cfg['reg'])
        vz=subset(z,va)
        init=base.logits(vz,oldfit)
        ref[va]=base.combine(vz,init)
        oof[va]=a.fuse(vz,init,a.evaluate(vz,x[va],heads,init))[0]
    dev=(d['at']>=DEV[0])&(d['at']<cutoff(HOLD))
    z0=subset(z,dev)
    p=oof[dev]
    p0=ref[dev]
    benchmark=rank_dev(z0,p0,base.choose(z0,p0,oldmodel['policy']),y[dev])
    rows=[]
    for cap in [.10,.15,.20,.25]:
        for scale in [.70,.85,1.]:
            for bonus in [0.,.03,.06,.09]:
                rule=dict(gap=cap,shrink=scale,bonus=bonus)
                first=select(z0,p,cfg['choice'],rule)
                metrics=rank_dev(z0,p,first,y[dev])
                excess=max(0.,metrics['band']-benchmark['band']+.02)+max(0.,metrics['follow']-benchmark['follow'])
                drop=max(0.,benchmark['recall']-metrics['recall'])
                objective=metrics['acc']+.1*metrics['prec']+.06*metrics['upset']-.4*excess-.3*drop
                rows.append(dict(rule=rule,**metrics,objective=objective))
    best=max(rows,key=lambda r:r['objective'])
    return dict(dev=benchmark,options=rows,best=best,base=digest(ROOT/'封存.json'),file=digest(Path(__file__)))

def guard():
    rec=rd(ROOT/'改选对照.json')
    if rec['base']!=digest(ROOT/'封存.json') or rec['file']!=digest(Path(__file__)):
        raise ValueError('改选对照依赖有变化')
    return rec['best']['rule']

if __name__=='__main__':
    if (ROOT/'改选对照.json').exists():
        raise FileExistsError('已有改选对照方案')
    result=rebuild()
    save(ROOT/'改选对照.json',result)
    print(result['dev'],result['best'])
