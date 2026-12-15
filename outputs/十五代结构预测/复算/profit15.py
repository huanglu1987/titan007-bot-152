"""独立收益估计。只用赛前报价、历史球队信号和成交活跃度，独立于赛果预测。"""
import numpy as np
from env15 import cash, valid, eligible, subset, CODES
NEW = ['相对平赔','初赔返还差','市场与初始分歧变化','方向投票率','方向投票变化','参考公司变动离散',
       '目标与同业相对变化','相对平赔变化','平局相对差','同业变价同向程度','成交与分歧','初始高赔档']
REG = [500.,2500.,10000.,40000.]
DISCOUNT=.75

def prepare(d):
    base,prior,price,w=cash.prepare(d)
    def blocks(q):
        ok=valid(q)
        p=np.divide(1.,q,out=np.zeros_like(q),where=ok[:,:,None])
        margin=p.sum(2)
        raw=p/np.where(ok,margin,1.)[:,:,None]
        peer=ok.copy()
        peer[:,0]=False
        n=peer.sum(1)[:,None]
        m=(raw*peer[:,:,None]).sum(1)/n
        votes=(np.eye(3)[raw.argmax(2)]*peer[:,:,None]).sum(1)/n
        lr=np.log(np.sqrt(m[:,0]*m[:,2])/m[:,1])
        return raw,margin,m,votes,lr,peer
    raw0,mg0,m0,v0,r0,ok0=blocks(d['opening'])
    raw,mg,m,v,r,ok=blocks(d['quotes'])
    match=ok0 & ok
    n=np.maximum(1,match.sum(1))[:,None]
    shift=raw-raw0
    change=(shift*match[:,:,None]).sum(1)/n
    spread=np.sqrt(np.sum((shift-change[:,None])**2*match[:,:,None],1)/n)
    same=np.sum(np.sign(shift)*match[:,:,None],1)/n
    low=(d['opening'].sum(1)/valid(d['opening']).sum(1)[:,None]).min(1).round(10)
    def col(x):
        return np.broadcast_to(x[:,None],m.shape)
    more=[col(r),col(mg0[:,0]-(mg0*ok0).sum(1)/ok0.sum(1)),(raw[:,0]-m)-(raw0[:,0]-m0),
          v,v-v0,spread,shift[:,0]-change,col(r-r0),col(r)*[0,1,0],same,
          spread*col(np.log1p(d['activity'][:,1])),col(low>=2.4)]
    mat=np.concatenate([base,np.stack(more,2)],2)
    if mat.shape[-1]!=len(cash.FEATURES)+len(NEW) or not np.isfinite(mat).all():
        raise ValueError('收益特征异常')
    return mat,prior,price,w

def fit(d,y,penalty):
    mat,prior,price,w=prepare(d)
    if not np.isin(y,[0,1,2]).all():
        raise ValueError('训练标签越界')
    mu=mat.mean(axis=(0,1))
    sd=mat.std(axis=(0,1))
    sd[sd<1e-8]=1.
    x=cash.transform(mat,mu,sd)
    e=cash.returns(price,y)-prior
    w=w*(price<=cash.MAX_PRICE)
    flat=x.reshape(-1,x.shape[-1])
    reg=np.full(flat.shape[1],penalty)
    reg[0]*=.1
    xtw=flat.T*w.ravel()
    inv=np.linalg.inv(xtw@flat+np.diag(reg))
    coef=inv@(xtw@e.ravel())
    # 按午报日聚合，同一场三方向不可视为三次独立观察。
    days,ix=np.unique(d['day'],return_inverse=True)
    sums=np.zeros((len(days),len(coef)))
    np.add.at(sums,ix,(x*(w*(e-x@coef))[:,:,None]).sum(1))
    cov=inv@sums.T@sums@inv
    return dict(n=len(y),last=str(max(d['at'])),features=cash.FEATURES+NEW,codes=list(CODES),
                penalty=penalty,mu=mu.tolist(),sd=sd.tolist(),coef=coef.tolist(),cov=cov.tolist())

def apply(d,model):
    if model['codes']!=list(CODES) or model['features']!=cash.FEATURES+NEW:
        raise ValueError('收益权重不匹配')
    ok=eligible(d['quotes'])
    out={k:np.full((len(ok),3),np.nan) for k in ['est','score','se']}
    if ok.any():
        mat,prior,price,w=prepare(subset(d,ok))
        x=cash.transform(mat,model['mu'],model['sd'])
        se=np.sqrt(np.maximum(0.,((x@np.asarray(model['cov']))*x).sum(2)))
        out['se'][ok]=se
        out['est'][ok]=prior+np.clip(x@np.asarray(model['coef']),-.08,.08)
        out['score'][ok]=out['est'][ok]-DISCOUNT*se
    return out
