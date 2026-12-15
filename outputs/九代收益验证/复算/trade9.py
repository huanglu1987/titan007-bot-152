"""只决定模拟方向，读不到任何赛果。实测与回放共用判定。"""
from model9 import *
def policies(d,models,live=False):
    time9(d)
    out={}
    idx=np.arange(len(d['sid']))
    for tag in ['main','none','no_line','no_cash','swap']+(['live'] if live else []):
        m=models[tag]
        code=m['excluded'];col=ORDER.index(code)
        p,fair,peer=probs9(d,m)
        for k in ([tag,'all','low','fair','draw'] if tag=='main' else [tag]):
            pv=fair if k=='fair' else p
            first=first9(d,pv)
            if k=='low':first=d['prices'].argmin(1)
            price=d['book'][:,col]
            ev=pv*(1.+(price-1.)*(1.-LOSS9))-1.
            allowed=(peer>=3)&(price.min(1)>1.)&d['eligible']
            if k in ('all','low','draw'):
                selected=np.where(allowed&((first==1) if k=='draw' else True),first,-1)
            else:
                best=np.where((price<=DECIMAL_MAX)&(price>1),ev,-np.inf).argmax(1)
                selected=np.where(allowed&(ev[idx,best]>=THRESHOLD)&(price[idx,best]<=DECIMAL_MAX),best,-1)
            yes=selected>=0
            out[k]=dict(prob=pv,first=first,peer=peer,available=allowed,sel=selected,
               price=np.where(yes,price[idx,selected],0.),ev=np.where(yes,ev[idx,selected],0.),
               code=np.full(len(idx),code),stamp=np.where(yes,d['qtime'][:,col],''))
    return out
def no_leak(d,model):
    # 变更报价商的本场临场价和延迟价，估值应逐元素不变。
    p,_,_=probs9(d,model)
    change=d['book'].copy();change[:,ORDER.index(model['excluded'])]=[5.5,3.5,1.76]
    check=probs9(d|{'book':change,'delay':change},model)[0]
    np.testing.assert_allclose(p,check,atol=1e-14,rtol=0)
def lock_holdout():
    assert not (J/'决策锁定.json').exists()
    w=load_weights()
    d=get9('hold')
    s=get9('train')
    assert not set(d['sid'])&set(s['sid']) and min(d['at'])>=START9 and max(s['at'])<prior(START9)
    assert not np.any(d['actual'])
    for m in w.values():no_leak(d,m)
    out=policies(d,w)
    payload=dict(sid=d['sid'])
    for k,r in out.items():payload.update({k+'_'+c:v for c,v in r.items()})
    np.savez_compressed(I/'留出决策.npz',**payload)
    data=[I/q for q in ['留出决策.npz','新组报价.gz','新组成交.gz','先前首发伤停.gz','hold.npz']]+[J/'模型锁定.json']
    lock=dict(when=now6(),n=len(d['sid']),signals={k:int((r['sel']>=0).sum()) for k,r in out.items()},
          digest={str(q.relative_to(J)):digest(q) for q in data})
    save(J/'决策锁定.json',lock);print(lock['signals'])
def unseal():
    record=json.loads((J/'决策锁定.json').read_text())
    for k,m in record['digest'].items():assert digest(J/k)==m,k
    d=get9('hold');w=load_weights()
    r=policies(d,w)
    with np.load(I/'留出决策.npz') as z:
        np.testing.assert_array_equal(z['sid'],d['sid'])
        for key,q in r.items():
            for c,v in q.items():np.testing.assert_array_equal(z[key+'_'+c],v)
    return d,r
if __name__=='__main__':lock_holdout()
