"""独立的单位净收益模型。输入中没有任何胜平负模型的概率或首选。"""
from shared14 import *
from itertools import product
COST=.02
MAX_PRICE=8.
SIGNAL_HURDLE=.03
FEATURES=['主胜','平局','客胜','参考概率','参考概率平方','去水分歧','同期减初盘','目标报价相对变化',
          '目标报价偏差','目标报价年龄','参考公司数','参考平均年龄','低水公司分歧','主客强度','休息差',
          '近期积分差','交手','赛事平局率','进球强度','比赛密度','历史样本','平局与低进球',
          '平局与接近程度','成交活跃度','近期成交占比','活跃度与变价','报价偏差与年龄','赔率离散与变价']
def returns(price,y,fee=COST):
    return np.where(np.arange(3)[None,:]==y[:,None],(price-1.)*(1.-fee),-1.)

def peers(q,age):
    # 不把待计价公司自身纳入市场参照。单独对各公司去水后加权。
    q=q[:,1:];age=age[:,1:]
    ok=valid(q)
    inv=np.divide(1.,q,out=np.zeros_like(q),where=q>1)
    margin=inv.sum(2)
    raw=inv/np.maximum(margin[:,:,None],1e-10)
    power=raw**(1.+.85*(margin-1.).clip(.0,.18)[:,:,None])
    fair=.5*raw+.5*power/np.maximum(power.sum(2,keepdims=True),1e-10)
    quality=np.array([1.8 if k=='177' else 1.2 if k=='545' else 1. for k in CODES[1:]])
    w=ok*quality*(.06/np.maximum(margin-1,.025)).clip(.5,1.6)/(1.+age/60.)**.5
    w/=np.maximum(w.sum(1,keepdims=True),1e-10)
    mu=(w[:,:,None]*fair).sum(1)
    sd=np.sqrt((w[:,:,None]*(fair-mu[:,None])**2).sum(1))
    pin=CODES[1:].index('177')
    return mu,sd,(fair[:,pin]-mu)*ok[:,pin,None],ok.sum(1),(age*w).sum(1)
def inputs(opening,quotes,age,activity,x):
    assert opening.shape==quotes.shape and x.shape[1]==59
    assert eligible(quotes).all() and (valid(opening).sum(1)>=5).all()
    m,sd,sharp,n,peer_age=peers(quotes,age)
    initial=peers(opening,np.zeros_like(age))[0]
    price=quotes[:,COL]
    current=1.+(1.-COST)*(price-1.)
    prior=m*current-1.
    change=m-initial
    shift=np.log(price/opening[:,COL])
    seen,trades,recent=activity.T
    count=np.log1p(trades)
    density=recent/(trades+3)
    flags=np.broadcast_to(np.eye(3),(len(x),3,3))
    side=np.array([1.,0.,-1.])
    draw=flags[:,:,1]
    block=lambda a:np.broadcast_to(np.asarray(a)[:,None],m.shape)
    age0=block(age[:,COL])
    data=[*flags.transpose(2,0,1),m,m*m,sd,change,shift,prior,age0,block(n),block(peer_age),sharp,
        side*block(x[:,0]),side*block(x[:,6]),side*block(x[:,2]),side*block(x[:,7]),
        block(x[:,10]),block(x[:,20]),side*block(x[:,41]),block(x[:,13]),draw*block(x[:,20]-2.7),
        draw*block(abs(m[:,0]-m[:,2])),block(count),block(density),change*block(count),prior*age0,sd*change]
    mat=np.stack(data,axis=2)
    assert mat.shape==(len(price),3,len(FEATURES)) and np.isfinite(mat).all()
    assert np.allclose(m.sum(1),1.)
    # 异方差权重，降低高赔率单场极端回报对拟合的影响。
    weight=1./np.maximum(.5,m*(1.-m)*current**2)
    return mat,prior,price,weight

def prepare(d):
    return inputs(*[d[k] for k in ('opening','quotes','age','activity','x')])

def transform(mat,center,scale):
    z=((mat-center)/scale).clip(-4.,4.)
    return np.concatenate([np.ones((*mat.shape[:2],1)),z],2)

def fit(d,y,penalty):
    mat,prior,price,w=prepare(d)
    assert len(y)==len(price) and np.isin(y,[0,1,2]).all()
    center=mat.mean(axis=(0,1))
    sd=mat.std(axis=(0,1))
    sd=np.where(sd<1e-8,1.,sd)
    design=transform(mat,center,sd)
    res=returns(price,y)-prior
    w=np.where(price<=MAX_PRICE,w,0.)
    xx=design.reshape(-1,design.shape[-1])
    xtw=xx.T*w.ravel()
    reg=np.full(xx.shape[1],penalty,dtype=float)
    reg[0]=penalty*.1
    inv=np.linalg.inv(xtw@xx+np.diag(reg))
    coef=inv@(xtw@res.ravel())
    # 同午报日、同场的三个结果不能视作独立。按日汇总梯度估计参数误差。
    scores=design*(w*(res-design@coef))[:,:,None]
    days,ix=np.unique(d['day'],return_inverse=True)
    sums=np.zeros((len(days),len(coef)))
    np.add.at(sums,ix,scores.sum(1))
    cov=inv@sums.T@sums@inv
    return dict(features=FEATURES,n=len(y),dates=len(days),last=str(max(d['at'])),penalty=penalty,center=center.tolist(),
                scale=sd.tolist(),coef=coef.tolist(),cov=cov.tolist())

def infer(model,d):
    if model['features']!=FEATURES:raise ValueError('收益模型输入定义不一致')
    mat,prior,price,w=prepare(d)
    design=transform(mat,model['center'],model['scale'])
    correction=np.clip(design@np.array(model['coef']),-.08,.08)
    se=np.sqrt(np.maximum(0.,((design@np.asarray(model['cov']))*design).sum(2)))
    est=prior+correction
    # 0.5 倍拟合误差为研究用保守折扣，不是盈利保证或概率区间。
    score=est-.5*se
    return dict(est=est,se=se,score=score,prior=prior)

def apply(d,model):
    n=len(d['sid'])
    result={k:np.full((n,3),np.nan) for k in ('est','se','score','prior')}
    ok=eligible(d['quotes'])
    if ok.any():
        pred=infer(model,subset(d,ok))
        for k,v in pred.items():result[k][ok]=v
    return result

def choose(price,score,bar):
    # 不读取结果首选。整场可以没有选择。
    reward=np.where((price>1.)&(price<=MAX_PRICE)&np.isfinite(score),score,-np.inf)
    return np.where(reward.max(1)>=bar,reward.argmax(1),-1)
def allocate(d,score,bar,period,limited=True):
    first=choose(d['quotes'][:,COL],score,bar)
    pick=first.copy()
    selected=np.where(pick>=0)[0]
    if not limited or not len(selected):return first,pick
    # 午报同时观察，临场按开球时刻排序。同一时点才允许按估计收益排序。
    seq=d['at'] if period=='临场' else d['day']
    order=np.lexsort((d['sid'][selected],-score[selected,pick[selected]],seq[selected]))
    used={};lg=set()
    for i in selected[order]:
        day=d['day'][i]
        key=(day,d['lg'][i])
        if used.get(day,0)>=3 or key in lg:
            pick[i]=-1
        else:
            used[day]=used.get(day,0)+1;lg.add(key)
    return first,pick
