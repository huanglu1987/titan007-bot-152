"""只用 1.50 ≤ 初赔 < 1.80 的历史样本学习四个结果。所有编码都从低赔球队视角出发。"""
from inputs7 import *
from scipy.special import softmax,expit,logit
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
def fit_rows(d):
    keep=d['at']<LIMIT
    x=cut6(d,keep)
    assert not np.any(x['group']=='新抽')
    return x,outcome6(x)
def group7(d):
    i,f,u,ok=view(d)
    assert ok.all() and band(d).all() and (d['n']>=5).all()
    a=f//2;b=1-a
    g,m=design(d)
    op=recouple(d['open']);current=recouple(d['now']);form=recouple(d['skill'])
    ah=recouple(d['ah'])
    p=.52*d['robust']+.27*d['prob']+.21*current
    def centered(p):
        h=p[i,f];loss=p[i,u];draw=p[:,1]
        return np.c_[logi(loss),logi(draw),logi(1-h),np.log(loss/draw)]
    def pair(x):return np.c_[x[i,u],x[:,1]]
    offset=centered(p)
    def add(name,z,has=ok):
        g[name]=(np.column_stack(z),has)
    role=d['role']
    ht=role[i,a,:7];at=role[i,b,7:14]
    recent=role[i,a,14:21];other=role[i,b,14:21]
    add('历史角色',[ht,at,ht[:,1]+at[:,3],ht[:,2]+at[:,2],recent[:,1]+other[:,3],
        recent[:,2]+other[:,2],recent[:,4]-other[:,4],recent[:,5],other[:,5],recent[:,6]+other[:,6]],(ht[:,0]>0)&(at[:,0]>0))
    add('赛前分歧',[pair(form-p),pair(d['baseprob']-p),pair(op-p),pair(current-op),pair(ah-p)*d['has'][:,None],
        d['rest']*(1-f),d['ht'],d['recentdraw'],d['respeed'],d['pace']-d['total'],d['neutral'],
        (d['total']>2.8)*(form[i,f]<.44),(d['count']>=3)*d['moves'],d['typical']])
    # 收缩不同来源之间的证据，避免用缺失标记代替方向。
    money=d['cash'];prev=money[:,3];last=money[:,4]
    both=(prev>0)&(last>0)&(money[:,1]>=3)
    flow=money[:,5:8];move=money[:,11:14]
    path=pair(flow)-flow[i,f,None]
    delta=pair(move)-move[i,f,None]
    change=pair(current-op)
    add('资金变化',[delta,delta*change,path*change,np.log((1+last)/(1+prev)),d['small']],both)
    att=d['att']
    rich=(att[:,:,5]>=2).all(1)
    press=att[i,a,9]-att[i,b,9]
    xi=d['xi'];ready=(xi[:,:,0]>=2).all(1)
    harm=xi[i,a,8:11]-xi[i,b,8:11]
    # 每条来源最多一票，价格变动与真实成交各自独立。
    hints=np.c_[current[i,f]-op[i,f]<-.035,form[i,f]-p[i,f]<-.085,
        (ah[i,f]-p[i,f]<-.045)&d['has'],(press<0)&rich,
        ready&((harm[:,1]>.6)|(harm[:,0]>1.65)),(path.max(1)>.12)&(money[:,1]>=3)]
    balance=(ht[:,1]+at[:,3]).clip(-.2,.2)
    lean=clip(.6*balance+.75*change[:,0]-.09*m['side']+.1*path[:,0]*(money[:,1]>=3),.18)
    tight=clip(.6*(ht[:,2]+at[:,2])+change[:,1]+.1*m['tight']+.1*path[:,1]*(money[:,1]>=3),.18)
    steer=np.c_[lean,tight,.52*(lean+tight),lean-tight]
    return g,offset,steer,hints.sum(1)
def logfit(x,off,t,penalty):
    n=len(t)
    def cost(w):
        a=off+x@w
        return (np.logaddexp(0,a).sum()-t@a+.5*penalty@(w*w))/n,(x.T@(expit(a)-t)+penalty*w)/n
    fit=minimize(cost,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,options={'ftol':1e-11,'gtol':1e-8})
    if not fit.success:raise ValueError(fit.message)
    return fit.x.tolist()
def train7(d,y):
    i,f,u,valid=view(d)
    assert valid.all() and band(d).all() and max(d['at'])<LIMIT
    g,off,_,_=group7(d)
    z,std=standard(g)
    # 对近似重复的信号和小样本输入施加较大惩罚。树只学习浅层交互。
    X=np.column_stack([*z.values(),np.ones(len(i))])
    result={'scaler':std,'n':len(y),'last':str(max(d['at'])),'models':[]}
    for j,target in enumerate([y==u,y==1,y!=f,y==u]):
        mask=(y!=f) if j==3 else valid
        n=int(mask.sum());v=target[mask].astype(float);x=X[mask];o=off[mask,j]
        ridge=np.concatenate([np.full(a.shape[1],max(145.,n*(.35 if k in ('基础','市场差异','赛前分歧') else .2))) for k,a in z.items()]+[[55.]])
        w=logfit(x,o,v,ridge)
        mat=xgb.QuantileDMatrix(x[:,:-1],label=v,base_margin=o,nthread=2,max_bin=24)
        booster=xgb.train(dict(objective='binary:logistic',max_bin=24,eta=.055,base_score=.5,max_depth=2,tree_method='hist',
            reg_lambda=39,min_child_weight=24,nthread=2,seed=712+j,colsample_bytree=.75,subsample=.85),mat,35)
        result['models'].append(dict(n=n,events=int(v.sum()),beta=w,tree=booster.save_raw(raw_format='json').decode()))
    return result
def predictions7(d,weights):
    g,off,steer,signals=group7(d)
    z,_=standard(g,weights['scaler'])
    x=np.column_stack(list(z.values()))
    linear=[];tree=[]
    for pars in weights['models']:
        beta=np.array(pars['beta'])
        linear.append(x@beta[:-1]+beta[-1])
        mo=xgb.Booster();mo.load_model(bytearray(pars['tree'],'utf8'));mo.set_param({'nthread':2})
        tree.append(mo.inplace_predict(x,base_margin=np.zeros(len(x)),predict_type='margin'))
    return off,np.column_stack(linear),np.column_stack(tree),steer,signals
def probability(d,raw,scale,weight):
    off,linear,tree,steer,signals=raw
    loss,draw,fail,conditional=expit(off+scale*clip(.68*linear+.32*tree,.60)+weight*steer).T
    no=.56*fail+.44*(loss+draw)
    opp=no*(.5*conditional+.5*loss/(draw+loss))
    p=np.c_[1-no,no-opp,opp].clip(.002,.99)
    p=p/p.sum(1)[:,None]
    return np.where((d['fav']==0)[:,None],p,p[:,::-1])
def fit_choice(d,y):
    tr=(d['at']<prior(VAL))&band(d)
    val=(d['at']>=VAL)&band(d)
    x=cut6(d,tr);q=cut6(d,val)
    w=train7(x,y[tr]);raw=predictions7(q,w)
    i,f,u,v=view(q);t=y[val]
    def assess(p):
        loss=(t==u);draw=t==1
        ll=-np.mean(np.log(p[i,t]))
        abl=roc_auc_score(loss,p[i,u]);abd=roc_auc_score(draw,p[:,1])
        bs=np.mean((p[i,u]-loss)**2)+np.mean((p[:,1]-draw)**2)
        return dict(loss=float(ll),brier=float(bs),auc_loss=float(abl),auc_draw=float(abd),
               criterion=float(ll+.5*bs-.12*abl-.1*abd))
    tests=[]
    for s,tau in product((.25,.6,1.,1.65),(.0,.55,1.)):
        r=probability(q,raw,s,tau)
        tests.append(assess(r)|dict(scale=s,weight=tau))
    pick=min(tests,key=lambda a:a['criterion'])
    pr=probability(q,raw,pick['scale'],pick['weight'])
    # 专门检查强行扩大两类覆盖的误判代价。只用10月预测分布设置各自的高风险线。
    cut=[float(np.quantile(pr[i,u],.97)),float(np.quantile(pr[:,1],.97))]
    return dict(fit=int(tr.sum()),validate=int(val.sum()),compare=assess(q['prob']),grid=tests,best=pick,tail=cut)
def choose7(d,p,v,key):
    i,f,u,ok=view(d)
    loss=p[i,u];draw=p[:,1];win=p[i,f]
    opp=np.where(loss>=draw,u,1)
    if key=='top':return p.argmax(1)
    if key=='main':
        # 强弱接近且两条独立线索同时提示热门风险，才放宽决策差距。
        switch=(v>=2)&(win<.428)&(np.maximum(loss,draw)>=.315)&(np.maximum(loss,draw)>=win-.074)
        return np.where(switch,opp,p.argmax(1))
    if key=='bold':
        switch=((v>=1)&(np.maximum(loss,draw)>.295)&(win<.465))|(win<.39)
        return np.where(switch,opp,p.argmax(1))
    raise KeyError(key)
