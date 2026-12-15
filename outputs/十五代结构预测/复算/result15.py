"""只接受时点合规的战绩先验和初始欧赔。三个二分类器及高赔档专项。"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from env15 import CODES

CAP = .08
SHARE = .70
HIGH_WEIGHT = .35
REG = [300., 1500., 6000.]
HEADS = ('平局','客胜给定非平','低赔方负')

def values(x, j):
    return x[np.arange(len(x)), j]

def gap(x):
    s = np.sort(x)
    return s[:,2] - s[:,1]

def design(p, book):
    if book.shape != (len(p),len(CODES),3) or p.shape != (len(book),3):
        raise ValueError('概率或公司列顺序不符')
    ok = (book > 1.).all(2)
    n = ok.sum(1)
    if (n < 5).any() or not np.isfinite(book).all() or (book > 1000).any() or (book[~ok] != 0).any():
        raise ValueError('需至少五家完整、有效初赔')
    if (p <= 0).any() or not np.allclose(p.sum(1),1.,atol=1e-9,rtol=0):
        raise ValueError('战绩先验无效')
    inv = np.divide(1.,book,out=np.zeros_like(book,dtype=float),where=ok[:,:,None])
    suminv = inv.sum(2)
    if ((suminv[ok]<.93)|(suminv[ok]>1.4)).any():
        raise ValueError('初盘三项倒数和异常')
    raw = inv / np.where(ok,suminv,1.)[:,:,None]
    m = raw.sum(1)/n[:,None]
    avg = book.sum(1)/n[:,None]
    order = avg.argsort(axis=1,kind='stable')
    f = order[:,0]
    best = values(avg,f).round(10)
    spread = values(avg,order[:,1])-values(avg,f)
    unique = spread>1e-10
    team = unique & (f!=1)
    high = best>=2.40
    sign = np.where(f==0,1.,np.where(f==2,-1.,0.))
    loss = np.where(f==2,0,2)
    logs = np.log(np.where(ok[:,:,None],book,1.))
    lr = logs[:,:,1] - .5*(logs[:,:,0]+logs[:,:,2])
    R = np.exp(lr.sum(1)/n)
    balance = np.abs((logs[:,:,2]-logs[:,:,0]).sum(1)/n)
    deltas = (raw-m[:,None])*ok[:,:,None]
    dispersion = np.sqrt((deltas**2).sum(1)/n[:,None])
    votes = (np.eye(3)[raw.argmax(2)]*ok[:,:,None]).sum(1)/n[:,None]
    # 针对每家公司只读取其相对综合初赔的偏差，缺席时为零。
    dev = deltas[:,:10,:]
    dis = (p.argmax(1)!=m.argmax(1)).astype(float)
    ph, pd, pa = p.T
    mh, md, ma = m.T
    form = np.column_stack([logit(pd),np.log(ph/pa),np.abs(ph-pa),gap(p),
                            pd-np.maximum(ph,pa),np.log(pd/np.sqrt(ph*pa))])
    market = np.column_stack([logit(md),np.log(mh/ma),balance,np.log(R),gap(m),
                              md-np.maximum(mh,ma),best,spread,n,suminv.sum(1)/n,
                              unique,high,dis,dispersion,votes,form[:,0]-logit(md),
                              np.abs(ph-mh),np.abs(pd-md),np.abs(pa-ma)])
    common = np.column_stack([form,market])
    side = np.column_stack([dev[:,:,0]-dev[:,:,2],dev[:,:,1]])
    upset = np.column_stack([sign,sign*(ph-pa),sign*(mh-ma),values(p,f),values(m,f),
                    values(votes,f),values(dispersion,f),values(p,f)-values(m,f),
                    dis,high,spread,best,pd,md,np.log(R),balance,
                    (dev[:,:,0]-dev[:,:,2])*sign[:,None],dev[:,:,1]])
    offsets = np.column_stack([logit(md),np.log(ma/mh),logit(values(m,loss))])
    return dict(p=p,m=m,low=best,unique=unique,f=f,team=team,high=high,loss=loss,
                offset=offsets,R=R,base=common,details=side,upset=upset)

def matrix(z,j,detail):
    if j==2:
        return z['upset'] if detail else z['upset'][:,:16]
    return np.column_stack([z['base'],z['details']]) if detail else z['base']

def fit_logit(X, offset, y, reg):
    center = X.mean(0)
    sd = X.std(0)
    sd[sd<1e-7]=1.
    x = np.column_stack([np.ones(len(y)),np.clip((X-center)/sd,-4,4)])
    penalty = np.full(x.shape[1],reg)
    penalty[0] = 10.
    def obj(w):
        eta = offset+x@w
        return (np.logaddexp(0.,eta)-y*eta).sum()+.5*penalty@(w*w), x.T@(expit(eta)-y)+penalty*w
    opt = minimize(obj,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-12})
    if not opt.success:
        raise RuntimeError(opt.message)
    return dict(n=len(y),mu=center.tolist(),sd=sd.tolist(),coef=opt.x.tolist())

def fit(z,y,mask,reg,detail):
    if not np.isin(y[mask],[0,1,2]).all():
        raise ValueError('训练标签越界')
    w = dict(reg=reg,detail=detail,codes=list(CODES),heads=list(HEADS))
    for key,valid in [('全域',mask),('均势',mask & z['high'])]:
        w[key]=[]
        data = [(valid,y==1),(valid & (y!=1),y==2),(valid & z['team'],y==z['loss'])]
        for j,(use,tgt) in enumerate(data):
            xx=matrix(z,j,detail)
            w[key].append(fit_logit(xx[use],z['offset'][use,j],tgt[use],reg if key=='全域' else max(300.,reg*.4)))
    return w

def logits(z,w):
    if w['codes']!=list(CODES) or w['heads']!=list(HEADS):
        raise ValueError('公司或模型定义不一致')
    out=[]
    for j in range(3):
        x=matrix(z,j,w['detail'])
        def apply(key):
            item=w[key][j]
            xx=np.clip((x-item['mu'])/item['sd'],-4.,4.)
            return expit(z['offset'][:,j]+item['coef'][0]+xx@np.asarray(item['coef'][1:]))
        a=apply('全域')
        blend=z['high']*HIGH_WEIGHT
        out.append(a+blend*(apply('均势')-a))
    return np.column_stack(out)

def combine(z,heads):
    draw,away,lose = heads.T
    remaining = 1-draw
    # 独立的低赔方失利概率用于修正非平局中的胜负分配。
    alt = np.where(z['f']==0,lose,remaining-lose)
    a = remaining*away
    a += .30*z['team']*(np.clip(alt,.005*remaining,.995*remaining)-a)
    joint = np.column_stack([remaining-a,draw,a])
    delta = joint-z['p']
    ratio = np.minimum(SHARE,CAP/np.maximum(np.abs(delta).max(1),1e-12))
    prob = z['p']+ratio[:,None]*delta
    if not np.allclose(prob.sum(1),1.) or (prob<=0).any():
        raise ValueError('合成概率无效')
    return prob

def biases(z):
    hot=np.eye(3)[z['f']]*z['unique'][:,None]
    return np.stack([np.broadcast_to([0.,1.,0.],hot.shape),-hot],axis=-1)

def learn_policy(z,prob,prior,dev):
    # 分档拟合选择成本。仅用前推开发样本估计整体目标，不用当天其他比赛分配首选。
    features=biases(z)
    policy=[]
    for high in [False,True]:
        use=dev & (z['high']==high)
        x=features[use]
        score=np.log(prob[use])
        ref=x[np.arange(len(x)),prior[use]].mean(0)
        goal=ref+[0.,.02]
        def dual(b):
            val=score+x@b
            best=val.argmax(1)
            return val.max(1).mean()-goal@b,x[np.arange(len(x)),best].mean(0)-goal
        opt=minimize(dual,[.1,.1],jac=True,bounds=[(-.5,.5),(0.,.5)],method='L-BFGS-B',
                     options={'ftol':1e-11,'maxls':80})
        if not opt.success:
            raise RuntimeError(opt.message)
        policy.append(dict(high=high,n=len(x),ref=ref.tolist(),adjust=opt.x.tolist()))
    return policy

def choose(z,prob,policy):
    costs=np.array([v['adjust'] for v in policy])[z['high'].astype(int)]
    score=np.log(prob)+(biases(z)*costs[:,None,:]).sum(2)
    return score.argmax(1)

def infer(p,opening,model):
    z=design(p,opening)
    heads=logits(z,model)
    prob=combine(z,heads)
    first=choose(z,prob,model['policy'])
    return dict(prob=prob,first=first,heads=heads,market=z['m'],low=z['low'],unique=z['unique'],
                f=z['f'],team=z['team'],R=z['R'],high=z['high'])
