"""Draw-balanced policy. Frozen on the December 2026 monthly training cutoff."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.special import expit, i0e, logit
from final57 import C, markets

FEAT=['mD', '开平', '固定平', '平共识', '平分散', '平变', '双方进球', '预期差', '泊松平', '盲平', '比分平', 'neutral']
def features_binary(v):
    gap=abs(v.mH-v.mA)
    small=v.双方进球<2.55
    close=gap<.115
    return np.c_[v[FEAT],gap,gap**2,v.mD**2,v.mD-v.盲平,v.mD-v.泊松平,
           v.平分散*gap,small*close,small*v.平分散,abs(v.mD-v.开平),v.平共识*v.盲平]
def bins(v):
    return ((abs(v.mH-v.mA)<.115).astype(int)*4+(v.双方进球<2.55).astype(int)*2+(v.平分散>=.012).astype(int))
def engineer(v,arr,goals):
    o,p,age=arr
    op,mid,_,_,_=markets(o,p,age)
    valid=o[:,:,0]>1

    odds=np.where((p[:,:,0]>1)[:,:,None],p,o)
    inv=1/odds.clip(1)
    probs=inv/inv.sum(2,keepdims=True)
    draw=probs[:,:,1]
    def avg(u):return (u*valid).sum(1)/valid.sum(1)
    mu,nu=goals.T
    # Difference of two independent Poisson scores, used only as an input
    s=2*np.sqrt(mu*nu)
    poisson=np.exp(s-mu-nu)*i0e(s)
    f=v.copy()
    f[['mH','mD','mA']]=mid
    f['开平']=op[:,1]
    f['平分散']=np.sqrt(avg((draw-avg(draw)[:,None])**2))
    f['平变']=mid[:,1]-op[:,1]
    fixed=[C.index(k) for k in ['281','82','104','177','115']]
    f['固定平']=draw[:,fixed].mean(1)
    f['平共识']=draw[:,fixed].min(1)
    f['双方进球']=mu+nu
    f['预期差']=abs(mu-nu)
    f['泊松平']=poisson
    return f

@lru_cache(maxsize=1)
def weights():
    with np.load(Path(__file__).with_name('balance.npz'),allow_pickle=False) as data:
        return dict(data)

def calibrated(v):
    w=weights()
    a=features_binary(v)
    lr=expit(((a-w['mean'])/w['std'])@w['coef']+w['bias'])
    score=np.full(len(v),w['gbBias'].item())
    for tree in w['trees']:
        node=tree[np.zeros(len(a),int)]
        while not node['is_leaf'].all():
            nxt=np.where(a[np.arange(len(a)),node['feature_idx']]<=node['num_threshold'],node['left'],node['right'])
            node=np.where(node['is_leaf'],node,tree[nxt])
        score+=node['value']
    raw=logit(.8*lr+.2*expit(score))
    q=expit(raw+w['ridge'][0]+w['ridge'][1]*np.clip((raw-w['mu'])/w['scale'],-3,3))
    for key,groups in [('lg',v.lg),('group',bins(v))]:
        q+=groups.map(dict(zip(w[key],w[key+'Shift']))).fillna(0).values
    return q.clip(.025,.65)

PROBS=['均衡版主胜概率','均衡版平局概率','均衡版客胜概率']

def apply(x,arr,goals):
    v=engineer(x,arr,goals)
    q=calibrated(v)
    # Same decisive-outcome ratio and decision margin as the research policy.
    sides=v[['融合胜','融合负']].values
    sides=sides/sides.sum(1,keepdims=True)*(1-q[:,None])
    probs=np.c_[sides[:,0],q,sides[:,1]]
    orig=v['57L'].values
    delta=q-probs[np.arange(len(v)),orig]
    x[PROBS]=probs
    x['均衡版']=np.where((q>=.292)&(delta>=-.085),1,orig)
