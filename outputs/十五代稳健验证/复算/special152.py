"""分解为低赔方不胜及不胜时打平，非目标档延用限幅版。"""
from env152 import *
from scipy.special import logit,expit

def target(z):
    return z['team']&(z['low']>=1.5)&(z['low']<1.8)

def features(z,x):
    p,m,f=z['p'],z['m'],z['f']
    sign=np.where(f==0,1.,-1.)
    form=x[:,[0,2,3,6,7,18,21,23,25,27,29,31,33,35,38,40,41,49,52,54]]*sign[:,None]
    goals=x[:,[4,10,11,13,19,20,24,28,30,36,37,46,47,48,53,57,58]]
    fp,mp=vector(p,f),vector(m,f)
    mat=np.column_stack([form,goals,z['upset'],p[:,1]-m[:,1],(fp-mp)*x[:,13],sign*(fp-mp)])
    return mat,logit(1.-mp),np.log(m[:,1]/vector(m,z['loss']))

def fit(z,x,y,reg):
    assert target(z).all() and np.isin(y,[0,1,2]).all()
    mat,u,v=features(z,x)
    failed=y!=z['f']
    return [base.fit_logit(mat,u,failed,reg),base.fit_logit(mat[failed],v[failed],y[failed]==1,reg)]

def specialist(z,x,w):
    mat,u,v=features(z,x)
    def estimate(off,r):
        val=((mat-r['mu'])/r['sd']).clip(-4.,4.)
        return expit(off+r['coef'][0]+val@np.array(r['coef'][1:]))
    fail=estimate(u,w[0])
    draw=estimate(v,w[1])*fail
    home=np.where(z['f']==0,1.-fail,fail-draw)
    raw=np.column_stack((home,draw,1.-draw-home))
    diff=raw-z['p']
    ratio=np.minimum(.70,.08/np.maximum(1e-12,np.abs(diff).max(1)))
    return z['p']+diff*ratio[:,None]

def challenge(z,prob,weight):
    # 只在决策层增加无赔率战绩证据。比分方向需同时考虑不胜风险及平负之间的可区分性。
    p=(1-weight)*prob+weight*z['p']
    alt=np.where(p[:,1]>=vector(p,z['loss']),1,z['loss'])
    margin=vector(p,alt)-vector(p,z['f'])
    return alt,margin

def infer(z,x,oldprob,first,cfg):
    ix=target(z)
    p=oldprob.copy()
    result=first.copy()
    if ix.any():
        g=subset(z,ix)
        p[ix]=specialist(g,x[ix],cfg['heads'])
        other,score=challenge(g,p[ix],cfg['form'])
        result[ix]=np.where(score>=cfg['cut'],other,g['f'])
    if not (np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(1),1.) and np.max(abs(p-z['p']))<=.080000001):
        raise ValueError('概率异常')
    return p,result

def train():
    d,y,x=joined()
    take=d['at']<cutoff(HOLD)
    z=base.design(d['p'][take],d['opening'][take])
    band=target(z)
    z=subset(z,band)
    at,x,y=d['at'][take][band],x[take][band],y[take][band]
    val=at>=DEV[0]
    losses=[]
    candidates=[]
    for reg in [500.,2500.,12500.]:
        pred=np.full((len(y),3),np.nan)
        for tr,va in splits(at):
            heads=fit(subset(z,tr),x[tr],y[tr],reg)
            pred[va]=specialist(subset(z,va),x[va],heads)
        ll=float(-np.log(vector(pred[val],y[val])).mean())
        losses.append(dict(reg=reg,loss=ll))
        candidates.append(pred[val])
    best=int(np.argmin([r['loss'] for r in losses]))
    prob=candidates[best]
    zz,yy=subset(z,val),y[val]
    grid=[]
    for w in [0.,.35,.70,1.]:
        other,margin=challenge(zz,prob,w)
        for tail in [.12,.14,.16,.18]:
            cut=float(np.quantile(margin,1.-tail))
            first=np.where(margin>=cut,other,zz['f'])
            s=scoring.accuracy(yy,first,prob,zz)
            per=[float((first[mask]==yy[mask]).mean()) for m in DEV[:-1] if (mask:=np.char.startswith(at[val],m[:7])).any()]
            obj=s['acc']+.10*(s['draw']['recall']+s['loss']['recall'])-.10*np.std(per)
            grid.append(dict(form=w,cut=cut,tail=tail,objective=float(obj),months=per,dev=s))
    bestrow=max(grid,key=lambda k:k['objective'])
    reg=losses[best]['reg']
    return dict(heads=fit(z,x,y,reg),reg=reg,losses=losses,grid=grid,best=bestrow,
                cut=bestrow['cut'],form=bestrow['form'],last=str(max(at)))
