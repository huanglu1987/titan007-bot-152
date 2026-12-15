"""五档有收缩的两阶段概率模型。临场估值排除用于模拟的本公司临场价。"""
from pre9 import *
from scipy.special import softmax,expit,logit
from target7 import logfit
from underdog6 import standard,view,cut6

def fair9(d,exclude):
    focus=ORDER.index(exclude)
    op=d['opening'];q=d['book']
    quality=np.array([2.4 if x=='177' else 1.35 if x in ('281','545') else 1. for x in ORDER])
    def norm_price(values,late=False):
        inv=np.divide(1.,values,out=np.zeros_like(values),where=values>0)
        margin=inv.sum(2)
        good=(margin>0);good[:,focus]=False
        fair=inv/np.maximum(margin[:,:,None],.01)
        power=softmax(np.log(fair.clip(min=.00001))*(1+.9*(margin-1).clip(.0,.20))[:,:,None],axis=2)
        ph=.45*fair+.55*power
        w=good*quality*(.055/(margin-1).clip(.035,.16)).clip(.55,1.5)
        if late:w=w/(1+d['age']/75)**.5
        weights=w/np.maximum(w.sum(1)[:,None],.00001)
        avg=(weights[:,:,None]*ph).sum(1)
        sd=np.sqrt((weights[:,:,None]*(ph-avg[:,None,:])**2).sum(1))
        return avg,good,ph,sd
    initial,has,opx,_=norm_price(op)
    new,valid,qx,sd=norm_price(q,True)
    nt=valid.sum(1);keep=nt>=3
    assert (has.sum(1)>=4).all()
    p=np.where(keep[:,None],new,initial)
    assert np.allclose(p.sum(1),1.,atol=1.e-9)
    sharp=ORDER.index('177')
    # 只取该公司仍可作为独立预测源时的尖锐市场偏差。
    special=(qx[:,sharp]-new)*(valid[:,sharp]&keep)[:,None]
    changed=(np.sign(qx-opx)*valid[:,:,None]).sum(1)/np.maximum(nt,1)[:,None]
    return p,initial,nt,sd,special,changed
def blocks(d,exclude):
    idx,f,u,ok=view(d)
    a=f//2;b=1-a
    p,op,n,sd,sharp,delta=fair9(d,exclude)
    def edge(x):return x[idx,f]-x[idx,u]
    def diff(x):return x[idx,a]-x[idx,b]
    offset=np.c_[logit(p[:,1]),np.log(p[idx,u]/p[idx,f])]
    g={}
    def put(key,items,sel):
        val=np.column_stack(items).astype(float)
        assert np.isfinite(val[sel]).all()
        g[key]=(val,sel)
    ready=n>=3
    put('赔率',[edge(p),p[:,1],f,d['n'],gaps(d),np.minimum(2,np.sort(d['prices'])[:,1]-np.min(d['prices'],1))],np.ones(len(p),bool))
    put('变化',[edge(p-op),p[:,1]-op[:,1],edge(delta),delta[:,1],sd[:,1],sd.sum(1),n,edge(sharp),sharp[:,1]],ready)
    t=d['tech'];s=diff(t);m=t.mean(1)
    put('射门',[s[:,3]-s[:,4],m[:,3]+m[:,4],s[:,1]-s[:,2]],(t[:,:,0]>=2).all(1))
    put('进攻质量',[s[:,9]-2.55*edge(p),m[:,6]+m[:,7],s[:,8]],(t[:,:,5]>=2).all(1))
    for key,col in [('主力','former'),('真实首发','actual')]:
        z=d[col];v=diff(z);mean=z.mean(1)
        put(key,[v[:,2],v[:,5],v[:,7],v[:,8],v[:,9],mean[:,2],mean[:,5],mean[:,9]],(z[:,:,4]==1).all(1))
        if key=='真实首发':
            put('当前伤停',[v[:,2],mean[:,2]],(z[:,:,0]>=3).all(1)&(z[:,:,2].sum(1)>0))
    z=d['health'];v=diff(z);m=z.mean(1)
    put('球员状态',[v[:,2],v[:,5],v[:,6],v[:,7],v[:,8],m[:,2],m[:,6]],(z[:,:,0]>0).all(1))
    cash=d['fund'];start=cash[:,3];end=cash[:,4]
    use=cash[:,1]>=3;two=use&(start>0)&(end>0)
    x=cash[:,5:8];now=cash[:,8:11];change=cash[:,11:14]
    put('方向',[edge(x),x[:,1],edge(now),now[:,1],edge(cash[:,14:17]),cash[:,15],np.log1p(cash[:,1])],use)
    put('转向',[edge(change),change[:,1],edge(change)*edge(p-op),np.log((end+1)/(start+1))],two)
    return g,offset,p,n

SKIP={'main':{'真实首发','当前伤停'},'no_line':{'主力','真实首发','当前伤停','球员状态'},
      'no_cash':{'真实首发','当前伤停','方向','转向'},'none':{'主力','真实首发','当前伤停','球员状态','方向','转向'},'live':set()}
def subset9(g,key):return {k:v for k,v in g.items() if k not in SKIP[key]}
def params9(x,off,y,u,base,local=False):
    lst=[]
    for j,(t,m) in enumerate([(y==1,np.ones(len(y),bool)),(y==u,y!=1)]):
        pen=np.full(x.shape[1],base);pen[-1]=55 if local else 85
        lst.append(logfit(x[m],off[m,j],t[m].astype(float),pen))
    return lst
def fit9(d,y,exclude,key):
    assert max(d['at'])<prior(START9)
    g,off,_,_=blocks(d,exclude)
    z,scaler=standard(subset9(g,key))
    x=np.column_stack([*z.values(),np.ones(len(y))])
    _,_,u,_=view(d)
    pooled=params9(x,off,y,u,480)
    shift=(x@np.array(pooled).T).clip(-.25,.25)
    fits=[]
    for b,name in enumerate(PRICE_BANDS):
        m=bands(d)==b
        assert m.sum()>0
        beta=params9(x[m],off[m]+shift[m],y[m],u[m],360,True)
        fits.append(dict(price=name,n=int(m.sum()),coef=beta))
    return dict(excluded=exclude,mode=key,n=len(y),last=max(d['at']).item(),standard=scaler,coef=pooled,bands=fits)
def probs9(d,model):
    g,off,p,n=blocks(d,model['excluded'])
    z,_=standard(subset9(g,model['mode']),model['standard'])
    x=np.column_stack([*z.values(),np.ones(len(p))])
    shift=(x@np.array(model['coef']).T).clip(-.25,.25)
    for b,fit in enumerate(model['bands']):
        m=bands(d)==b
        if m.any():shift[m]+=(x[m]@np.asarray(fit['coef']).T).clip(-.18,.18)
    draw,loss=expit(off+.55*shift.clip(-.36,.36)).T
    forecast=np.c_[(1-draw)*(1-loss),draw,(1-draw)*loss]
    forecast=np.where((view(d)[1]==0)[:,None],forecast,forecast[:,::-1])
    assert np.isfinite(forecast).all() and (forecast>0).all() and np.allclose(forecast.sum(1),1.)
    return forecast,p,n
def first9(d,p):
    # 固定首选规则单独评价，不影响模拟方向。
    best=p.argmax(1)
    draw=(p[:,1]>=.303)&(p.max(1)-p[:,1]<=.078)&(np.abs(p[:,0]-p[:,2])<=.125)
    return np.where(draw,1,best)
def time9(d):
    assert (d['n']>=5).all()
    assert (d['days']==np.array([batch(a) for a in d['at']])).all()
def names9(tag):
    return [J/'复算'/(s+'.py') for s in ('sample9','design9','pre9','model9','trade9')]+[J/'检验方案.json',I/'技术历史.gz',I/'旧训练报价.gz',I/'train.npz',A/'临场成交.gz',L/'训练赛果.npz',P/'十月验证.json']
def freeze_train():
    assert not (J/'模型锁定.json').exists()
    seal_inputs()
    d=get9('train');time9(d)
    with np.load(L/'训练赛果.npz') as z:
        lookup=dict(zip(z['sid'],z['y']))
    y=np.array([lookup[k] for k in d['sid']])
    paths=names9('train');summary={}
    for kind in ['main','no_line','no_cash','none','swap','live']:
        m=fit9(d,y,ALT9 if kind=='swap' else KEY9,'main' if kind=='swap' else kind)
        path=W9/(kind+'.json');paths.append(path);save(path,m)
        summary[kind]=[e['n'] for e in m['bands']]
        if kind!='live':assert '真实首发' not in m['standard']
    meta=dict(when=now6(),n=len(y),first=str(min(d['at'])),last=str(max(d['at'])),models=summary,
              sources={str(p.relative_to(J.parent)):digest(p) for p in paths})
    save(J/'模型锁定.json',meta)
    print('训练已封存',len(y),summary['main'],flush=True)
def load_weights():
    m=json.loads((J/'模型锁定.json').read_text())
    for name,h in m['sources'].items():assert digest(J.parent/name)==h,name
    return {k:json.loads((W9/(k+'.json')).read_text()) for k in m['models']}
if __name__=='__main__':freeze_train()
