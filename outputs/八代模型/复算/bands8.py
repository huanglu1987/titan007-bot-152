"""五档各自学习平局和分胜负时非热门胜出。稀疏阵容与成交另加共享斜率。"""
from signals8 import *
from scipy.special import i0e
def build(d):
    i,f,u,valid=view(d);a=f//2;b=1-a
    def diff(x):return x[i,a]-x[i,b]
    def edge(x):return x[i,f]-x[i,u]
    def dc(p):return np.c_[p[:,1],edge(p)]
    p=d['robust'];op=recouple(d['open']);now=recouple(d['now'])
    form=recouple(d['skill']);ah=recouple(d['ah'])
    ref=.56*p+.17*d['prob']+.27*now
    # 赔率只作先验，首选在验证集上校准；第2任务按有胜负条件建模。
    base=np.c_[logi(ref[:,1]),np.log(ref[i,u]/ref[i,f])]
    g={}
    def add(name,values,ok=None):
        x=np.column_stack(values).astype(float)
        mask=np.ones(len(i),bool) if ok is None else ok
        assert np.isfinite(x[mask]).all(),name
        g[name]=(x,mask)
    low,sec,_=np.sort(d['prices']).T
    total=np.where(d['has'],d['total'],d['pace']).clip(1.25,5.)
    line=np.where(d['has'],abs(d['hand']),np.abs(edge(ref))*1.9)
    # 双泊松同分概率。用盘口总进球及强弱差得出，非本场实际射门。
    v=np.sqrt(np.maximum(total**2-line**2,.01))
    poi=i0e(v)*np.exp(v-total)
    near=sec-low
    add('cal',[ref[:,1],edge(ref),low,near.clip(max=2),f,gaps(d),d['n'],d['count'],d['cup'],d['women'],
               d['friendly'],d['neutral'],d['ageleague'],d['redraw'],d['recentdraw'],d['rest']*(1-f)])
    add('goal',[poi-ref[:,1],total,d['pace']-total,d['typical'],d['ht']-total,d['respeed'],
                abs(edge(form)),dc(form-ref),dc(now-op),dc(now-p),dc(ah-p)*d['has'][:,None],
                ((near<.4)&(total<2.4)),abs(line),d['history']*(1-f),d['relatives']])
    z=d['changes']
    add('prices',[d['moves'],d['age'],d['disp'][:,1],d['spread'][:,1],dc(z[:,:3]),dc(z[:,3:6]),
       (1-f)*(d['strong'][:,1]-d['recent'][:,1]),np.maximum(0,edge(op-now))*np.maximum(0,edge(op-form))],d['observed']>=2)
    role=d['role'];hf=role[i,a,:7];ha=role[i,b,7:14];rf=role[i,a,14:21];ra=role[i,b,14:21]
    add('form',[hf[:,1]+ha[:,3],hf[:,2]+ha[:,2],hf[:,4]-ha[:,4],rf[:,1]+ra[:,3],rf[:,2]+ra[:,2],
        rf[:,4]-ra[:,4],rf[:,6]+ra[:,6]],(hf[:,0]>0)&(ha[:,0]>0))
    t=d['att'];m=t.mean(1);s=diff(t)
    add('shot',[s[:,1]-s[:,2],s[:,3]-s[:,4],s[:,10],m[:,3]+m[:,4],m[:,1]+m[:,2],s[:,12]-edge(ref)*6],
             (t[:,:,0]>=2).all(1))
    add('xg',[s[:,6],s[:,7],s[:,9]-edge(ref)*2.75,s[:,8],m[:,6]+m[:,7]-total,m[:,8],abs(s[:,9])],
        (t[:,:,5]>=2).all(1))
    t=d['xi'];s=diff(t);m=t.mean(1)
    add('old',[s[:,1],s[:,2],s[:,3],s[:,8],s[:,9],s[:,11],s[:,12].clip(-10,10),m[:,2],m[:,8],m[:,9]],
        (t[:,:,0]>=2).all(1))
    def compare_lineups(name,t):
        s=diff(t);m=t.mean(1)
        add(name,[s[:,2],s[:,5],s[:,6],s[:,7],s[:,8],s[:,9],s[:,10],m[:,2],m[:,5],m[:,8],m[:,9],
            abs(s[:,9]),s[:,9]*edge(now-op)],(t[:,:,4]>0).all(1))
    compare_lineups('prevxi',d['prevxi'])
    t=d['core'];s=diff(t);m=t.mean(1)
    add('key',[s[:,2:9],s[:,10:],m[:,2],m[:,6],m[:,7],d['fpl'][:,:,4].mean(1),
       diff(d['fpl'])[:,4]],(t[:,:,0]>0).all(1))
    def movement(name,t):
        shift=dc(t[:,11:14]);cash=dc(t[:,5:8]);two=(t[:,3]>0)&(t[:,4]>0)
        add(name,[cash,dc(t[:,8:11]),dc(t[:,14:17]),np.log1p(t[:,1]),np.log1p(t[:,2]),cash*dc(now-op)],t[:,1]>=3)
        add(name+'turn',[shift,cash*shift,shift*dc(now-op),np.log((t[:,4]+1)/(t[:,3]+1))],(t[:,1]>=3)&two)
    cash=d['cash'][:,:17].copy();cash[:,14:17]/=(500+cash[:,2,None])
    movement('fund',cash)
    if 'near' in d:movement('late',d['near'])
    if 'retro' in d:compare_lineups('team',d['retro'])
    return g,base

def logits(y,u):
    return [(np.ones(len(y),bool),(y==1).astype(float)),(y!=1,(y==u).astype(float))]
def model(z,offset,y,u,weights,penalty,bias=False):
    X=np.column_stack([*z.values()]+([np.ones(len(y))] if bias else []))
    reg=np.concatenate([np.full(a.shape[1],penalty*weights.get(k,1.)) for k,a in z.items()]+([np.array([80.])] if bias else []))
    return [logfit(X[m],offset[m,j],v[m],reg) for j,(m,v) in enumerate(logits(y,u))]
def apply(z,pars,bias=False):
    X=np.column_stack([*z.values()]+([np.ones(len(next(iter(z.values()))))] if bias else []))
    return X@np.asarray(pars).T

EXTRA={'old','prevxi','key','fund','fundturn','shot','xg','form','late','lateturn','team'}
OMIT={'noon':{'late','lateturn','team'},'noxi':{'old','prevxi','key','late','lateturn','team'},
       'noflow':{'fund','fundturn','late','lateturn','team'},'bare':{'old','prevxi','key','fund','fundturn','late','lateturn','team'},
       'near':{'team'},'scenario':set()}
def subsets(g,kind):
    return {k:v for k,v in g.items() if k not in OMIT[kind]}
def train(d,y,kind):
    assert max(d['at'])<LIMIT
    i,f,u,ok=view(d)
    groups,base=build(d);g=subsets(groups,kind)
    z,params=standard(g)
    # 共有数据只共享稀疏变量的斜率，分档残差和截距分别训练。
    shared={k:v for k,v in z.items() if k in EXTRA}
    pen={'old':1.2,'key':.38,'team':.76,'fundturn':.58,'lateturn':.58,'late':.8,'form':1.6,'xg':1.2}
    beta=model(shared,base,y,u,pen,max(355.,len(i)*.074))
    adj=base+clip(apply(shared,beta),.42)
    out=dict(beta=beta,n=int(len(i)),end=str(max(d['at'])),params=params,kind=kind,bands=[])
    for b,name in enumerate(PRICE_BANDS):
        idx=bands(d)==b;count=int(idx.sum())
        small={k:v[idx] for k,v in z.items()}
        weights={k:(2. if k in EXTRA else 1.) for k in small}
        part=model(small,adj[idx],y[idx],u[idx],weights,max(250.,count*.49),True)
        out['bands'].append(dict(price=name,n=count,draw=int(sum(y[idx]==1)),opp=int(sum((y==u)&idx&ok)),beta=part))
    return out
def predict8(d,m,scale=1.):
    g,base=build(d);z,_=standard(subsets(g,m['kind']),m['params'])
    adj=clip(apply({k:v for k,v in z.items() if k in EXTRA},m['beta']),.42)
    result=base.copy()
    for b,x in enumerate(m['bands']):
        j=bands(d)==b
        if not j.any():continue
        delta=apply({k:v[j] for k,v in z.items()},x['beta'],True)
        result[j]+=scale*clip(delta+adj[j],.52)
    eq,loss=expit(result).T
    p=np.c_[(1-eq)*(1-loss),eq,(1-eq)*loss]
    return np.where((view(d)[1]==0)[:,None],p,p[:,::-1])

def call8(d,p,cut,gap,edge):
    i,f,u,ok=view(d)
    form=recouple(d['skill']);now=recouple(d['now']);op=recouple(d['open']);ah=recouple(d['ah'])
    def adv(a):return a[i,u]-a[i,f]
    slow=np.where(d['has'],d['total']<=2.38,d['pace']<=2.5)
    flat=(abs(adv(form))<.14)&(form[:,1]>=.258)
    tight=(now[:,1]>.284)&(abs(adv(now))<.16)
    votes=slow.astype(int)+flat.astype(int)+tight.astype(int)
    # 首选平局门槛只看赛前，不能事后按目标命中场数补齐。
    draw=(p[:,1]>=cut)&((p.max(1)-p[:,1])<=gap)&((votes>=2)|(p[:,1]>=cut+.021))
    loss=((adv(form)>.02).astype(int)+(adv(now-op)>.036).astype(int)+(adv(ah)>.005)*d['has']+(adv(now)>.015).astype(int))
    flip=(loss>=2)&(p[i,u]>.295)&(p[i,u]>p[:,1])&(adv(p)>=-edge)
    return np.where(draw,1,np.where(ok&flip,u,p.argmax(1)))

def audit_policy(d,y,p,pick):
    i,f,u,ok=view(d)
    def n(x):return int(x.sum())
    return dict(n=len(y),hit=n(pick==y),agree=n((pick==d['fav'])&(d['fav']>=0)),draw=n(pick==1),hitD=n((pick==1)&(y==1)),
        opp=n(ok&(pick==u)),hitU=n(ok&(pick==u)&(y==u)),ll=float(-np.log(p[i,y]).mean()))
def calibrate(d,y):
    trainmask=d['at']<prior(VAL);val=d['at']>=VAL
    fit=cut6(d,trainmask);q=cut6(d,val);out=y[val]
    mo=train(fit,y[trainmask],'noon')
    base=audit_policy(q,out,q['prob'],q['five'])
    candidates=[]
    for k in (.20,.55,.90):
        p=predict8(q,mo,k)
        for c,g,e in product([.286,.296,.306],[.068,.088,.108],[.012,.033,.056]):
            stats=audit_policy(q,out,p,call8(q,p,c,g,e))
            # 优先总体首选，兼顾首平、直接识别失利和较少照选低赔；限制首平样本量流失。
            precision=(stats['hitD']+16)/(stats['draw']+50)
            utility=stats['hit']+.15*stats['hitD']+.10*stats['hitU']-.035*stats['agree']+125*precision-850*stats['ll']
            eligible=stats['draw']>=.88*base['draw'] and stats['agree']<base['agree'] and stats['opp']>=base['opp']
            candidates.append(dict(scale=k,cut=c,gap=g,edge=e,utility=utility,eligible=bool(eligible),**stats))
    feasible=[a for a in candidates if a['eligible']]
    best=max(feasible or candidates,key=lambda a:a['utility'])
    return dict(n=len(fit['sid']),until=str(max(fit['at'])),fromdate=str(min(q['at'])),base=base,grid=candidates,feasible=len(feasible),best=best)

def guarded(d,p,choice):
    # 保留五代已有且没有强反证的首选，弱势方须有概率及球队实力或变价支撑。
    i,f,u,ok=view(d)
    old=d['five']
    def edge(a):return a[i,u]-a[i,f]
    form=recouple(d['skill']);curr=recouple(d['now']);op=recouple(d['open'])
    support=((edge(form)>.025).astype(int)+(edge(curr-op)>.02).astype(int)+(edge(curr)>-.008).astype(int)+
             (d['has']&(edge(recouple(d['ah']))>0)).astype(int))
    guard=(old==1)&(p[:,1]>.27)&(p.max(1)-p[:,1]<.125)
    eq=(call8(d,p,choice['cut'],choice['gap'],0)==1)
    if choice['style']=='补平':eq|=old==1
    if choice['style']=='择平':eq&=p[:,1]>recouple(d['open'])[:,1]+.003
    switch=(p[i,u]>p[:,1])&(p[i,u]>=.30)&((edge(p)>.018)|((support>=2)&(edge(p)>=-choice['edge'])))
    out=np.where(guard|eq,1,np.where(switch,u,np.where(old==1,p.argmax(1),old)))
    return np.where(ok,out,old)
def select8(d,y):
    ana=calibrate(d,y)
    early=d['at']<prior(VAL);hold=d['at']>=VAL
    x=cut6(d,early);q=cut6(d,hold);t=y[hold]
    fit=train(x,y[early],'noon')
    base=ana['base'];choices=[]
    for scale in [.20,.55,.90]:
        p=predict8(q,fit,scale)
        for cut,gap,edge,style in product([.292,.304],[.068,.09],[.0,.025,.05],['补平','择平']):
            one=dict(scale=scale,cut=cut,gap=gap,edge=edge,style=style)
            pred=guarded(q,p,one)
            a=audit_policy(q,t,p,pred)
            priority=a['hit']+.12*a['hitD']+.1*a['hitU']-.02*a['agree']-1250*a['ll']+110*(a['hitD']+16)/(a['draw']+50)
            feasible=a['draw']>=.94*base['draw'] and a['agree']<base['agree'] and a['opp']>=.9*base['opp']
            choices.append(one|a|dict(feasible=bool(feasible),utility=priority))
    ana['retention']=choices
    ana['primary']=max([e for e in choices if e['feasible']] or choices,key=lambda w:w['utility'])
    return ana
