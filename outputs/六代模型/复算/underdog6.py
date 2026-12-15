"""热门视角的多任务模型。所有场次保留，判别平局、热门不胜和热门直接输球。"""
from signals6 import *
from scipy.special import expit,logit
from scipy.optimize import minimize
import xgboost as xgb
from inputs5 import recouple
from choices import supported
def cut6(d,sel):return {k:v[sel] for k,v in d.items()}
def logi(x):return logit(np.clip(x,.005,.995))
def view(d):
    i=np.arange(len(d['sid']))
    f=np.where(d['prices'][:,0]<=d['prices'][:,2],0,2)
    u=2-f
    valid=(f==d['fav'])
    return i,f,u,valid
def clip(x,t=1.):return np.clip(x,-t,t)
def design(d):
    i,f,u,valid=view(d)
    home=f//2
    away=1-home
    sg=1-f
    p=d['robust'].clip(.003,.993)
    low,mid,high=np.sort(d['prices']).T
    def col(x):return x[i,f]-x[i,u]
    age=d['age'];mk=recouple(d['now']);op=recouple(d['open'])
    sport=recouple(d['skill'])
    ah=recouple(d['ah'])
    money=d['cash'];t=d['att'];s=d['xi'];a=d['fpl']
    priceChange=col(mk-op)
    over=col(sport-p)
    sv=d['changes']
    group={}
    # 各块单独处理。历史缺失时整块贡献固定为零。
    def append(k,raw,has):
        group[k]=(np.column_stack(raw),has)
    common=[p[i,f],p[:,1],p[i,u],p[i,f]**2,np.abs(col(p)),low,np.minimum(2.,mid-low),
          (low<1.5),(low<1.8),(low<2.1),(mid-low<.4),sg,d['n'],d['count'],d['ageleague'],d['women'],d['cup'],d['friendly'],
          d['total'],d['hand']*sg,np.abs(d['hand']),d['depth'],d['pace'],d['typical'],d['redraw'],d['relatives'],
          over,sport[:,1]-p[:,1],col(ah-p)*d['has'],(ah[:,1]-p[:,1])*d['has'],sg*d['dev'][:,1],d['dev'][:,0],d['low']]
    append('基础',common,np.ones(len(f),bool))
    append('市场差异',[priceChange,mk[:,1]-op[:,1],d['moves'],age,d['disp'][:,0]+d['disp'][:,2],d['spread'][:,1],
          col(sv[:,:3]),sv[:,1],col(sv[:,3:6]),sv[:,4],sv[:,6:].sum(1),
          sg*(d['sharp'][:,1]-d['recent'][:,1]),sg*(d['late'][:,1]-d['strong'][:,1]),
          (priceChange<-.04)*(over<-.06),np.minimum(priceChange,0)*np.maximum(-over,0),priceChange*d['moves']],d['observed']>0)
    def diff(a):return a[i,home]-a[i,away]
    def mean(a):return (a[:,0]+a[:,1])/2
    ts=diff(t); tm=mean(t)
    shot=(t[:,:,0]>=2).all(1); xgh=(t[:,:,5]>=2).all(1)
    append('射正',[ts[:,1]-ts[:,2],ts[:,3]-ts[:,4],ts[:,10],ts[:,11],tm[:,3]+tm[:,4],tm[:,1]+tm[:,2],
          abs(ts[:,12]),ts[:,12]-col(p)*6,tm[:,11]],shot)
    append('预期进球',[ts[:,6],ts[:,7],ts[:,8],ts[:,9],abs(ts[:,9]),tm[:,6]+tm[:,7],tm[:,8],
          ts[:,9]-col(p)*2.75,ts[:,9]-(ts[:,3]-ts[:,4])*.3,np.minimum(t[:,:,5].min(1),6)],xgh)
    style=(s[:,:,0]>=2).all(1)
    ds=diff(s);ms=mean(s)
    append('阵容',[ds[:,1],ds[:,2],ds[:,3],ds[:,4],ds[:,5],ds[:,6],ds[:,7],ms[:,2],ms[:,3],ms[:,5],ds[:,12].clip(-10,10)],style)
    append('过往伤停',[ds[:,8],ds[:,9],ds[:,10],ds[:,11],ms[:,8],ms[:,9],ms[:,10]],style&(s[:,:,8:12].sum((1,2))>0))
    af=diff(a);avg=mean(a);fpl=a[:,:,0].min(1)>0
    append('英超出勤',[af[:,1],af[:,2],af[:,3],af[:,4],af[:,5],af[:,6],af[:,7],avg[:,4],avg[:,5]],fpl)
    # 同一胜平负市场内的三个独立是非合约。少于3笔成交时不使用。
    early=money[:,3];latest=money[:,4]
    hascash=money[:,1]>=3; twoper=(early>=1)&(latest>=1)
    flow=money[:,5:8];net=money[:,8:11];delta=money[:,11:14]
    append('成交',[col(flow),flow[:,1],col(net),net[:,1],col(delta)*twoper,delta[:,1]*twoper,
          col(money[:,14:17])/(money[:,2]+500),money[:,15]/(money[:,2]+500),
          np.log1p(money[:,1]),np.log1p(money[:,2]),(latest-early)/(money[:,1]+2),
          col(flow)*priceChange,(col(flow)<-.05)&(priceChange<-.015)],hascash)
    # 方向先验受限于几百分点的修正。阵容、历史压力与当期伤停来源分开。
    effort=clip(.12*(ts[:,3]-ts[:,4])-.65*col(p),1)*shot
    quality=clip(.55*ts[:,9]-1.25*col(p),1)*xgh
    xi=clip(-.18*ds[:,2]-.12*ds[:,3],1)*style
    injury=-clip(.12*ds[:,8]+.28*ds[:,9]+.11*ds[:,10])*style
    actual=-clip(5.*af[:,4]+1.3*af[:,7])*fpl
    sentiment=clip(1.75*col(flow)+.7*col(delta)*twoper)*hascash
    side=clip(.28*effort+.44*quality+.12*xi+.14*injury+.3*actual+.38*sentiment)
    tight=clip((2.6-tm[:,6]-tm[:,7])*xgh*.55+(8.5-tm[:,3]-tm[:,4])*shot*.09+.45*flow[:,1]*hascash)
    evidence=np.column_stack((priceChange<-.027,over<-.052,(col(ah-p)<-.035)&d['has'],side<-.09,
                          (quality<-.25)&xgh,(sentiment<-.16)&hascash,(actual<-.14)&fpl))
    # 各目标的概率分别拟合，以保留直接输球和平局的差别。
    pp=d['robust']
    sides=np.column_stack((pp[i,f],pp[:,1],pp[i,u]))
    offset=np.column_stack((logi(1-sides[:,0]),logi(sides[:,2]),logi(sides[:,1]),np.log(sides[:,2]/sides[:,0])))
    meta=dict(side=side,tight=tight,alert=evidence.sum(1),f=f,u=u,valid=valid,shift=priceChange,off=offset)
    return group,meta
def standard(data,params=None):
    z={};info={}
    for key,(x,has) in data.items():
        if params is None:
            avg=x[has].mean(0) if has.any() else np.zeros(x.shape[1])
            sd=x[has].std(0) if has.any() else np.ones(x.shape[1])
            sd[sd<1e-6]=1.
            info[key]=dict(mean=avg.tolist(),sd=sd.tolist(),n=int(has.sum()))
        else:
            avg,sd=params[key]['mean'],params[key]['sd']
        z[key]=np.where(has[:,None],np.clip((x-avg)/sd,-3.5,3.5),0.)
    return z,info
def solve(z,t,offset):
    # 各输入块使用收缩，避免小样本的伤停或几笔大单主导决策。
    n=len(t)
    reg=np.concatenate([np.full(x.shape[1],max(540,n*(.5 if k=='基础' else .22))) for k,x in z.items()]+[[240.]])
    x=np.column_stack([*z.values(),np.ones(n)])
    def objective(w):
        score=offset+x@w
        return (np.logaddexp(0.,score).sum()-score@t+.5*reg@(w*w))/n,(x.T@(expit(score)-t)+reg*w)/n
    res=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'gtol':1e-8,'ftol':1e-11})
    if not res.success:raise RuntimeError(res.message)
    return res.x
def train6(d,y):
    assert max(d['at'])<LIMIT and len(d['at'])==len(y)
    g,v=design(d)
    z,info=standard(g)
    q={'standard':info,'trees':[],'coef':[],'training':len(y),'last':str(max(d['at']))}
    for j,target in enumerate([y!=v['f'],y==v['u'],y==1,y==v['u']]):
        mask=v['valid']&((y!=1) if j==3 else True)
        xx={k:x[mask] for k,x in z.items()}
        t=target[mask].astype('f4')
        off=v['off'][mask,j]
        q['coef'].append(solve(xx,t,off).tolist())
        train=xgb.QuantileDMatrix(np.column_stack(list(xx.values())),label=t,base_margin=off,nthread=2,max_bin=40)
        b=xgb.train(dict(objective='binary:logistic',base_score=.5,eta=.037,max_depth=2,reg_lambda=88,
                nthread=2,tree_method='hist',seed=509+j,max_bin=40,subsample=.88,colsample_bytree=.79,min_child_weight=50),train,39)
        q['trees'].append(b.save_raw(raw_format='json').decode())
    return q
def raw(d,model):
    g,meta=design(d);z,_=standard(g,model['standard'])
    x=np.ascontiguousarray(np.column_stack(list(z.values())))
    lin=np.column_stack((x,np.ones(len(x))))@np.array(model['coef']).T
    tree=[]
    for k in model['trees']:
        b=xgb.Booster();b.load_model(bytearray(k,'utf8'));b.set_param({'nthread':2})
        tree.append(b.inplace_predict(x,base_margin=np.zeros(len(x)),predict_type='margin'))
    return meta,lin,np.column_stack(tree)
def probs(d,result,scale,priorweight):
    meta,lin,tree=result
    x=meta['side'];t=meta['tight']
    key=np.column_stack([-.13*x+.04*t,-.17*x-.04*t,.10*t-.035*x,-.19*x])
    scores=meta['off']+scale*clip(.68*lin+.32*tree,.35)+priorweight*key
    fail,loss,draw,opp=expit(scores).T
    pp=np.c_[.47*(1-fail)+.13*(1-draw-loss)+.40*(1-draw)*(1-opp),
            .77*draw+.23*(fail-loss),
            .47*loss+.13*(fail-draw)+.40*(1-draw)*opp]
    pp=np.clip(pp,.002,.995)
    pp/=pp.sum(1)[:,None]
    r=np.where((meta['f']==0)[:,None],pp,pp[:,::-1])
    return np.where(meta['valid'][:,None],r,d['prob'])
def choose6(d,result,p,mode):
    v=result[0];i,f,u,valid=view(d)
    old=d['five'];new=p.argmax(1)
    if mode=='最高':return np.where(valid,new,old)
    cand=supported(d,p)
    strict=(old==1)&(p[:,1]>=.278)&(p.max(1)-p[:,1]<=.125)
    if mode=='校准':
        return np.where(valid,np.where(strict,1,cand),old)
    # 让原有的近似平局判断保留竞争机会；新增冷门须同时有多项赛前支持。
    delta=p[i,f]-p[i,u]
    extra=(p[i,u]>=.295)&(p[i,u]>=p[:,1])&(v['alert']>=2)
    margin={'谨慎':.0,'均衡':.032,'拓展':.062,'首平':.032,'对照':.0}[mode]
    flip=extra&(delta<=margin)
    risk=(d['prob'][i,f]-p[i,f]>.008)|(v['shift']<-.022)|(v['side']<-.08)
    draw=(p[:,1]>=.294)&(p.max(1)-p[:,1]<=.083)&((v['tight']>.08)|(v['alert']>0))
    if mode=='首平':draw|=(p[:,1]>=.288)&(p.max(1)-p[:,1]<=.105)&(v['tight']>.07)
    keep=(old==u)&(delta<.055)&(p[i,u]>=.294)
    out=np.where(strict,1,np.where(flip|keep,u,np.where(draw,1,cand)))
    if mode=='谨慎':
        out=np.where((old!=1)&(new!=1)&(new!=old)&risk,new,np.where(strict|draw,1,old))
    if mode=='对照':out=np.where(strict,1,np.where(flip,u,cand))
    return np.where(valid,out,old)
def all_inputs(d):
    return cut6(d,d['at']<LIMIT)
def outcome6(d):
    with np.load(L/'训练赛果.npz') as f:
        np.testing.assert_array_equal(d['sid'],f['sid']);return f['y']

def anchored(d,result,p,level,drawmode):
    """挑出低赔方的反面证据，只让接近的场次改变首选。"""
    v=result[0];i,f,u,valid=view(d)
    base=d['five']
    form=recouple(d['skill']);market=recouple(d['now'])
    def diff(a):return a[i,u]-a[i,f]
    # 实力、赛前变赔、赛前让球和额外证据，是四种不同的来源。
    signal=np.column_stack([diff(form)>.015, (v['shift']<-.025)&(d['moves']>0),
        (diff(recouple(d['ah']))>.015)&d['has'],v['side']<-.06])
    vote=signal.sum(1)
    favloss=(p[i,u]>=p[:,1]-.007)&(p[i,u]>=.295)&(
        ((vote>=2)&(diff(p)>=-level))|((vote>=1)&(diff(p)>.018)))
    # 选平时限制与最强项差距。放开档只在两方接近且存在低比分支持时才选平。
    slow=(d['has']&(d['total']<=2.35))|(v['tight']>.085)
    flat=(abs(diff(form))<.1)&(form[:,1]>=.265)
    odds=(market[:,1]>.284)&(abs(diff(market))<.13)
    draw_ok=(slow.astype(int)+flat.astype(int)+odds.astype(int))>=2
    gap=p.max(1)-p[:,1]
    if drawmode=='收窄':
        drop=(base==1)&((p[:,1]<.277)|(gap>.111))&(~draw_ok)
    else:drop=np.zeros(len(base),bool)
    make=(p[:,1]>=.303)&(gap<.068)&draw_ok
    if drawmode=='放开':make|=(p[:,1]>=.291)&(gap<=.086)&draw_ok&slow
    if drawmode=='保持':make&=False
    out=np.where((base==f)&favloss,u,np.where(drop,p.argmax(1),np.where(make&(base==f),1,base)))
    return np.where(valid,out,base)
