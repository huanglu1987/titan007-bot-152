"""15.1 赛果。平局和非平局下弱方胜出分开学习，用连续的首选成本取代两档跳变。"""
from env151 import *
from scipy.special import expit,logit,softmax,logsumexp
from scipy.optimize import minimize
KNOTS=[1.30,1.65,1.95,2.25,2.55]
BOUNDS=[1.50,1.80,2.10,2.40]
PENALTIES=[1000.,4000.,16000.]
GOAL_F=.02
GOAL_D=1.08
MAX_MOVE=.08

def fields(z,x):
    m,p=z['m'],z['p']
    # 将胜负方向旋转到同一坐标，主胜与客胜初赔相同或平赔最低时不作球队失利判断。
    sign=np.where(z['f']==0,1.,-1.)
    def sides(a):
        return a*sign[:,None]
    strength=sides(x[:,[0,2,3,6,7,8,18,21,22,23,25,26,27,29,31,33,34,35,38,39,40,41,49,52,54]])
    goal=x[:,[4,10,11,13,19,20,24,28,30,36,37,46,47,48,53,57,58]]
    gap=np.abs(m[:,0]-m[:,2])
    hist=np.abs(p[:,0]-p[:,2])
    dl=logit(m[:,1])
    total=x[:,20]
    common=np.column_stack([goal,hist,gap,gap**2,logit(p[:,1]),dl,np.log(z['R']),
                  m[:,1]-p[:,1],hist-gap,z['low'],z['high'],x[:,10]*gap,(total-2.5)*gap,
                  np.abs(x[:,54]),x[:,36]-x[:,10]*2,x[:,37]*(1-gap)])
    draw=np.column_stack([common,z['details'][:,10:]])
    weak=z['loss']
    market=vector(m,weak)/(1-m[:,1])
    form=vector(p,weak)/(1-p[:,1])
    shift=np.column_stack([common,strength,z['upset'][:,:16],logit(market),logit(form),
          (market-form)*(1-gap),sides(z['details'][:,:10])])
    return [(draw,dl),(shift,logit(market))]

def fit(z,x,y,mask,reg):
    assert np.isin(y[mask],[0,1,2]).all()
    w=[]
    for (xx,offset),sel,target in zip(fields(z,x),[mask,mask&z['team']&(y!=1)],[y==1,y==z['loss']]):
        w.append(base.fit_logit(xx[sel],offset[sel],target[sel],reg))
    return w

def evaluate(z,x,w,old_heads):
    pred=[]
    for (xx,offset),v in zip(fields(z,x),w):
        st=((xx-v['mu'])/v['sd']).clip(-4.,4.)
        pred.append(expit(offset+v['coef'][0]+st@np.array(v['coef'][1:])))
    dr,weak=pred
    non_draw=np.where(z['f']==0,weak,1-weak)
    non_draw=np.where(z['team'],non_draw,old_heads[:,1])
    return np.column_stack([dr,non_draw,weak*(1-dr)])

def fuse(z,old_heads,extra):
    # 两代专项权重等分，在融合层再限制赔率与校正项的总影响。
    heads=(old_heads+extra)*.5
    heads[~z['team'],2]=old_heads[~z['team'],2]
    prob=base.combine(z,heads)
    assert np.max(abs(prob-z['p']))<=MAX_MOVE+1e-12
    return prob,heads

def basis(low):
    return np.column_stack([np.interp(low,KNOTS,b) for b in np.eye(len(KNOTS))])

def decision_score(z,p,weight):
    # 单场选择允许更高的战绩权重，尤其是低赔和战绩分歧大的比赛。
    market=z['m']
    d=np.abs(z['p']-market).max(1)
    more=weight*np.clip(.5+3*d,.5,1.)
    return np.log(p*(1-more[:,None])+z['p']*more[:,None])

def costs(z,prob,ref,weight):
    # 用开发集拟合分布约束的对偶变量，单场推理不需要知道其它比赛。
    x=base.biases(z)
    phi=basis(z['low'])
    score=decision_score(z,prob,weight)
    target=x[np.arange(len(x)),ref].copy()
    target[:,0]*=GOAL_D
    target[:,1]+=GOAL_F*z['unique']
    goal=phi.T@target/len(ref)
    def objective(flat):
        b=flat.reshape(-1,2)
        val=score+np.einsum('ijk,ik->ij',x,phi@b)
        expected=(softmax(val/.012,axis=1)[:,:,None]*x).sum(1)
        grad=phi.T@expected/len(ref)-goal+.001*b
        loss=.012*logsumexp(val/.012,axis=1).mean()-(goal*b).sum()+.0005*(b*b).sum()
        return loss,grad.ravel()
    fit=minimize(objective,np.zeros(2*len(KNOTS)),method='L-BFGS-B',jac=True,
          bounds=[(-.5,.7),(0.,.9)]*len(KNOTS),options=dict(maxiter=300,ftol=1e-13,gtol=1e-8))
    if not fit.success:
        raise RuntimeError(fit.message)
    return dict(form=weight,coefficients=fit.x.reshape(-1,2).tolist())

def choose(z,prob,policy):
    s=decision_score(z,prob,policy['form'])
    b=basis(z['low'])@np.array(policy['coefficients'])
    return (s+np.einsum('ijk,ik->ij',base.biases(z),b)).argmax(1)

def infer(p,opening,x,params,oldmodel):
    z=base.design(p,opening)
    t=base.logits(z,oldmodel)
    extra=evaluate(z,x,params['heads'],t)
    prob,heads=fuse(z,t,extra)
    out={k:z[k] for k in ['f','unique','team','low','high','R','m']}
    return dict(**out,prob=prob,first=choose(z,prob,params['choice']),heads=heads)
