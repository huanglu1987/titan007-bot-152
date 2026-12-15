"""前推开发和决策锁定，不读取10月起结算结果选参。"""
from env151 import *
import outcome151 as a
import risk151 as b

def build(d,y,x,model):
    at=d['at']
    z=base.design(d['p'],d['opening'])
    learn=at<cutoff(HOLD)
    y=np.where(learn,y,-1)
    dev=(at>=DEV[0])&learn
    # 按月重建15.0的样本外基础层，禁止用9月底模型回填开发期。
    probs={reg:d['p'].copy() for reg in a.PENALTIES}
    for tr,va in splits(at):
        anchor=base.fit(z,y,tr,model['reg'],model['detail'])
        zz=subset(z,va)
        oldheads=base.logits(zz,anchor)
        for reg in a.PENALTIES:
            new=a.fit(z,x,y,tr,reg)
            extra=a.evaluate(zz,x[va],new,oldheads)
            probs[reg][va]=a.fuse(zz,oldheads,extra)[0]
    ll={str(reg):float(-np.log(vector(v[dev],y[dev])).mean()) for reg,v in probs.items()}
    reg=float(min(ll,key=ll.get))
    pred=probs[reg][dev]
    sub=subset(z,dev)
    ref=bot12.first(sub['p'])
    grid=[]
    for w in [0.,.25,.5,.75]:
        rule=a.costs(sub,pred,ref,w)
        first=a.choose(sub,pred,rule)
        s=scoring.accuracy(y[dev],first,pred,sub)
        obj=s['acc']+.10*s['draw']['precision']+.10*s['draw']['recall']+.05*s['loss']['recall']
        grid.append(dict(rule=rule,acc=s['acc'],draw=s['draw'],loss=s['loss'],follow=s['follow'],obj=obj))
    best=max(grid,key=lambda r:r['obj'])
    return dict(reg=reg,ll=ll,choices=grid,choice=best['rule'],heads=a.fit(z,x,y,learn,reg),
                last=str(max(at[learn])),n=int(learn.sum()))

def main():
    if (ROOT/'封存.json').exists():
        raise FileExistsError('已封存，请用 verify151.py 复核')
    model=prev.load_models()
    TEMP.mkdir(exist_ok=True)
    d,y,x=joined()
    cfg={'A':build(d,y,x,model['赛果'])}
    print('赛果',[(j['rule']['form'],j['acc'],j['draw']['precision'],j['follow']) for j in cfg['A']['choices']],flush=True)
    for tag in TIMES:
        cfg[tag]=b.fit_profit(tag)
        print(tag,cfg[tag]['dev'],cfg[tag]['supported'],flush=True)
    save(ROOT/'参数.json',cfg)
    hold=d['at']>=HOLD
    ans=a.infer(d['p'][hold],d['opening'][hold],x[hold],cfg['A'],model['赛果'])
    np.savez_compressed(TEMP/'赛果.npz',sid=d['sid'][hold],**ans)
    for tag in TIMES:
        inputs=load14(tag)
        ds=subset(inputs,inputs['at']>=HOLD)
        v=cfg[tag]
        est=income.apply(ds,model[tag])
        op=b.pick(ds,est,tag,v['mode'],v['limit'])
        np.savez_compressed(TEMP/(tag+'.npz'),sid=ds['sid'],**op)
    save(ROOT/'封存.json',dict(version='15.1',time=stamp(),config=digest(ROOT/'参数.json'),base=digest(G/'锁定.json'),
        source={p:digest(ROOT/'复算'/p) for p in ['env151.py','outcome151.py','risk151.py','train151.py']},
        decisions={tag:digest(TEMP/(tag+'.npz')) for tag in ['赛果',*TIMES]},dev=DEV,cutoff=cutoff(HOLD),
        features=digest(W/'matrix.npz')))
if __name__=='__main__':
    main()
