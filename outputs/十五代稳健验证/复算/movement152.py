"""初盘到赛前的变化，只读两次都有报价的同一公司。用于独立的临场复核。"""
from live152 import *

def movement(ds):
    init,late=ds['opening'],ds['quotes']
    both=valid(init)&valid(late)
    count=both.sum(1)
    available=count>=3
    def fair(q):
        odds=np.where(both[:,:,None],q,1.)
        inv=1./odds
        return inv/inv.sum(2,keepdims=True)
    shift=fair(late)-fair(init)
    # 按中位数抗离群，每家公司等权。三项重新居中后限制单项对决策分数的改动。
    delta=np.zeros((len(init),3))
    delta[available]=np.nanmedian(np.where(both[:,:,None],shift,np.nan)[available],axis=1)
    delta-=delta.mean(1,keepdims=True)
    return available,delta

def ranking(z,p,delta,rule):
    v=rule['form']*z['p']+(1.-rule['form'])*p
    v+=(rule['scale']*delta).clip(-.08,.08)
    alt=np.where(v[:,1]>=vector(v,z['loss']),1,z['loss'])
    return alt,vector(v,alt)-vector(v,z['f'])

def update(z,ds,p,default,policy):
    ok,delta=movement(ds)
    ix=ok&special.target(z)
    alt,score=ranking(z,p,delta,policy)
    adjusted=default.copy()
    adjusted[ix]=np.where(score[ix]>=policy['cut'],alt[ix],z['f'][ix])
    return adjusted,ix,delta

def data():
    d,y,x=joined()
    main=d['cohort']=='main'
    ds,lab=period('临场')
    for k in ('sid','opening','at'):
        np.testing.assert_array_equal(ds[k],d[k][main])
    np.testing.assert_allclose(ds['x'],x[main])
    np.testing.assert_array_equal(lab['y'],y[main])
    return ds,base.design(d['p'][main],ds['opening']),lab['y']

def train():
    d,z,y=data()
    use=special.target(z)&(d['at']<cutoff(HOLD))
    d,z,y=subset(d,use),subset(z,use),y[use]
    ok,delta=movement(d)
    cfg=params()['A']
    val=ok&(d['at']>=DEV[0])
    oof=np.zeros((len(y),3))
    for tr,va in splits(d['at']):
        heads=special.fit(subset(z,tr),d['x'][tr],y[tr],cfg['reg'])
        oof[va]=special.specialist(subset(z,va),d['x'][va],heads)
    grid=[]
    zz=subset(z,val)
    for scale in [0.,.5,1.,1.5,2.]:
        for weight in [.0,.35,.70]:
            rule=dict(scale=scale,form=weight)
            alt,margin=ranking(zz,oof[val],delta[val],rule)
            cut=float(np.quantile(margin,.88))
            first=np.where(margin>=cut,alt,zz['f'])
            m=scoring.accuracy(y[val],first,oof[val],zz)
            obj=m['acc']+.1*(m['loss']['recall']+m['draw']['recall'])
            grid.append(dict(**rule,cut=cut,metrics=m,objective=obj))
    return dict(best=max(grid,key=lambda k:k['objective']),grid=grid,base=digest(R/'研究锁定.json'),src=digest(Path(__file__)))

def rule():
    v=rd(R/'变价锁定.json')
    if v['base']!=digest(R/'研究锁定.json') or digest(Path(__file__))!=v['src']:
        raise ValueError('变价版不匹配')
    return v['best']

def study(ds,z,y,prob,oldfirst,specfirst):
    verified,ix,delta=update(z,ds,prob,specfirst,rule())
    sel={'15.1':oldfirst,'15.2':specfirst,'变价':verified}
    out={}
    for group,which in [('同场',ix),('整档',special.target(z))]:
        if not which.any():
            continue
        out[group]={}
        for k,v in sel.items():
            g=scoring.accuracy(y[which],v[which],prob[which],subset(z,which))
            out[group][k]={m:g[m] for m in ('n','hit','acc','follow','draw','no_win','loss')}
        out[group]['差值区间']=scoring.interval(ds['day'][which],(verified==y)[which],which[which],(oldfirst==y)[which],which[which])
    return out,verified,ix,delta

def hold():
    d,z,y=data()
    test=d['at']>=HOLD
    d,z,y=subset(d,test),subset(z,test),y[test]
    res=q.estimate(z['p'],d['x'],d['opening'],prev.load_models(),load151(),guard.guard())
    first=res['limited']
    prob,initial=special.infer(z,d['x'],res['prob'],first,params()['A'])
    stats,adjusted,ix,delta=study(d,z,y,prob,first,initial)
    writecsv(R/'临场变价专项.csv',['ID','开球','最低初赔','匹配三家','主胜变动','平局变动','客胜变动','15.1','15.2','变价复核','结果'],
             ([d['sid'][i],d['at'][i],z['low'][i],int(ix[i]),*delta[i],*[LABELS[v[i]] for v in (first,initial,adjusted,y)]]
              for i in np.flatnonzero(special.target(z))))
    save(R/'变价检验.json',stats)
    print([(k,v['n'],v['acc'],v['follow'],v['loss']['hit']) for k,v in stats['同场'].items() if isinstance(v,dict)])

if __name__=='__main__':
    if not (R/'变价锁定.json').exists():
        v=train()
        save(R/'变价锁定.json',v)
        print(v['best'])
    hold()
