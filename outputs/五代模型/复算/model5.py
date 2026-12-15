"""将平局与非平局条件下的胜负分别校准，再还原为归一化胜平负概率。"""
from inputs5 import axes,recouple,np,logit,expit
from scipy.optimize import minimize
import xgboost as xgb

def cut(d,k):
    return {name:v[k] for name,v in d.items() if name!='target'}
def odds_features(d,drift=True):
    orig=d['open']
    live=d['now'] if drift else orig
    ah=d['ah']
    has=d['has'].astype(float)
    news=d['change'] if drift else np.zeros_like(orig)
    count=d['n']; line=d['hand']; total=d['total']
    reliable=np.minimum(d['count'],3)/3
    # 完整的午前变赔信息越多，首盘的参考权重越小。
    moves=d['moves'] if drift else np.zeros_like(count)
    q=orig+news*np.array([.92,.99])
    a=(ah-q).clip([-.38,-.80],[.38,.80])
    independent=(d['skill']-q).clip([-.44,-1.15],[.44,1.15])
    left=d['dev'].copy()
    # 让球历史模型的残差带有赛历盘自身偏置。将平均量与球队差异分别处理。
    left[:,0]-=.06
    left[:,1]-=.014
    left*=has[:,None]
    reach=np.clip(1.-.65*moves,.35,1.)
    center=q.copy()
    center[:,0]+=(.16+.08*reliable)*(a[:,0]+.065)*has+.065*independent[:,0]+.57*left[:,0]
    center[:,1]+=(.11+.08*reliable)*reach*a[:,1]*has+.075*independent[:,1]+.54*left[:,1]
    # 对平局信号使用主客对称的量。胜负支路用带方向的量。
    shift=np.abs(orig[:,1]+news[:,1])-np.abs(orig[:,1])
    tight=(np.abs(q[:,1])<.50).astype(float)
    delta=d['strong']-d['common']
    later=d['late']-d['common']
    drift_extra=(d['sharp']-d['recent']) if drift else (d['strong']-d['late'])
    price=np.sort(d['prices'],axis=1)
    gap=price[:,1]-price[:,0]
    common=np.column_stack([orig[:,0],np.abs(q[:,1]),q[:,1]**2,has*(total-2.6),has*np.abs(line),
        d['disp'][:,1],d['disp'][:,0]+d['disp'][:,2],d['age'],d['margin'],reliable,d['n'],
        delta[:,0],later[:,0],news[:,0],shift,drift_extra[:,0],moves,(gap<.40),(price[:,0]<1.8)])
    draw=np.column_stack([common,a[:,0]*has,abs(a[:,1])*has,d['asd'][:,1],left[:,0],abs(left[:,1]),
        independent[:,0],np.abs(d['skill'][:,1])-np.abs(q[:,1]),d['form'][:,0]-q[:,0],
        d['score'][:,0]-q[:,0],d['low'],d['typical'],d['pace'],d['recentdraw'],d['redraw'],d['relatives'],
        d['respeed'],d['ageleague'],d['women'],d['friendly'],d['cup'],d['mid'],d['ht'],d['depth']])
    side=np.column_stack([q[:,1],q[:,1]*q[:,0],np.tanh(q[:,1]),a[:,1]*has,a[:,1]*reliable,left[:,1],
        news[:,1],news[:,1]*reliable,delta[:,1],later[:,1],drift_extra[:,1],independent[:,1],
        d['past'][:,1]-q[:,1],d['form'][:,1]-q[:,1],d['score'][:,1]-q[:,1],
        d['history'],d['venue'],d['maindiff'],d['rest'],d['neutral'],d['depth'],
        d['women'],d['ageleague'],d['friendly'],q[:,1]*(d['n']<7),q[:,1]*d['margin'],
        (tight*independent[:,1]),tight*(a[:,1])*has])
    return center,draw,side,left,independent

def logistic(x,y,off,penalty):
    m=x.mean(0); sd=np.where(x.std(0)<1e-5,1.,x.std(0))
    z=np.c_[((x-m)/sd).clip(-3.5,3.5),np.ones(len(x))]
    lam=np.full(z.shape[1],penalty,dtype=float)
    lam[-1]=.035
    def loss(beta):
        t=off+z@beta
        return np.mean(np.logaddexp(0.,t)-t*y)+.5*lam@(beta**2), z.T@(expit(t)-y)/len(y)+lam*beta
    sol=minimize(loss,np.zeros(len(lam)),jac=True,method='L-BFGS-B',options=dict(gtol=1e-8,ftol=1e-12))
    if not sol.success:raise RuntimeError(sol.message)
    return {'mean':m.tolist(),'std':sd.tolist(),'coef':sol.x.tolist(),'n':len(y)}
def correction(x,f):
    z=np.c_[((x-f['mean'])/f['std']).clip(-3.5,3.5),np.ones(len(x))]
    return z@np.array(f['coef'])
def train(d,y,drift=True):
    center,draw,side,_,_=odds_features(d,drift)
    both=np.c_[draw,side]
    spec={}
    for j,x in enumerate((draw,side)):
        i=(y!=1) if j else np.ones(len(y),bool)
        truth=(y==(0 if j else 1)).astype(float)
        off=center[:,j]
        model=logistic(x[i],truth[i],off[i],.45 if j else .65)
        full=xgb.QuantileDMatrix(both[i],label=truth[i],base_margin=off[i],nthread=2,max_bin=32)
        tree=xgb.train(dict(objective='binary:logistic',base_score=.5,max_depth=2,max_bin=32,nthread=2,
            tree_method='hist',eta=.043,min_child_weight=56,subsample=.92,colsample_bytree=.69,
            reg_lambda=65,seed=139+j),full,32)
        spec[str(j)]={'ridge':model,'tree':tree.save_raw(raw_format='json').decode()}
    return spec

def probabilities(d,spec,drift=True):
    center,draw,side,left,independent=odds_features(d,drift)
    a=np.zeros_like(center);b=np.zeros_like(center)
    both=np.ascontiguousarray(np.c_[draw,side])
    for j,x in enumerate((draw,side)):
        f=spec[str(j)]
        a[:,j]=correction(x,f['ridge'])
        t=xgb.Booster()
        t.load_model(bytearray(f['tree'],'utf8'));t.set_param({'nthread':2})
        b[:,j]=t.inplace_predict(both,predict_type='margin',base_margin=np.zeros(len(a)))
    # 预设三种结合强度。保持同一训练目标和比赛清单。
    learned=center+.72*a+.28*b
    variants={'分支校准':learned,'稳健融合':center+.38*a+.21*b,'竞技增强':learned+independent*[.035,.085]+.25*left}
    return {name:recouple(x) for name,x in variants.items()}

def decide(p,floor,dist):
    # 以高平局概率为先，同时限制与最强胜负项的差。两项越接近，可放宽少量平局最低概率。
    gap=p.max(1)-p[:,1]
    raw=p.argmax(1)
    allow=(p[:,1]>=floor)&(gap<=dist)&(p[:,1]-.17*gap>=floor-.009)
    return np.where(allow,1,raw)
