"""五家公司门槛、同公司午前信息和球队强弱信号。不会给缺少五组有效报价的比赛生成预测。"""
from sample import *
from transfer import input_basic,extra,apply
from markets import indexes,estimates,annotate31,trim,prior,f31,M
from predict import valid_euro
from signals import asian_views,label_market,can_blend
from model import LABELS,hour
from football import norm
import numpy as np
from scipy.special import logit,expit
from threadpoolctl import threadpool_limits
from datetime import datetime

def eligible(rows):
    out=[]
    for v in rows:
        r=trim(v)
        assert not {'hg','ag','score','y'} & r.keys()
        r['eu']=valid_euro(r)
        r['snapshot']={k:q for k,q in r['snapshot'].items() if k in r['eu']}
        if len(r['eu'])>=5:out.append(r)
    assert len({v['sid'] for v in out})==len(out)
    return out

def earlier():
    old=[]
    for r in read(MARKET):
        if r['at']<'2025-08-01':
            old.append({k:v for k,v in r.items() if k not in ('hg','ag')})
    return eligible(old+list(read(D/'开发参照.gz')))

def axes(p):
    p=norm(p.clip(.001,.999))
    return np.c_[logit(p[:,1]),np.log(p[:,0]/p[:,2])]
def recouple(x):
    draw,home=expit(x).T
    return np.c_[(1-draw)*home,draw,(1-draw)*(1-home)]
def company(rows):
    # 观测时点不晚于正午。只比较同一公司，未见变盘明细时沿用初盘。
    pos=[];op=[];end=[];quality=[];recent=[];ages=[];valid=[]
    for i,r in enumerate(rows):
        assert len(r['eu'])>=5
        until=r['batch']+' 12:00'
        noon=hour(until)
        snaps=r.get('snapshot',{})
        for k,v in r['eu'].items():
            assert v[3]<until and v[3]<r['at']
            a=snaps.get(k,v) if len(snaps)>=3 else v
            assert v[3]<=a[3]<until and 1<min(a[:3])<=max(a[:3])<=1000 and .93<=sum(1/z for z in a[:3])<=1.4
            op.append(v[:3]);end.append(a[:3]);pos.append(i)
            valid.append(k in snaps and len(snaps)>=3)
            quality.append(1.7 if k=='177' else 1.25 if k in ('281','545') else 1.)
            ages.append(noon-hour(v[3]));recent.append(noon-hour(a[3]))
    i=np.asarray(pos)
    cnt=np.bincount(i)
    def avg(x,w=1.):
        x=np.asarray(x)
        weights=np.broadcast_to(w,len(i))
        if x.ndim==1:return np.bincount(i,x*weights)/np.bincount(i,weights)
        return np.column_stack([avg(z,weights) for z in x.T])
    def aggregate(x,age):
        inv=1./np.asarray(x);over=inv.sum(1)-1
        fair=norm(inv)
        lfair=np.log(fair)
        # 降低同场明显偏离其余报价者以及长时间未更新报价的权重。
        diff=np.max(np.abs(fair-avg(fair)[i]),1)
        reliability=np.clip(.07/np.maximum(.02,over),.52,2.2)*np.asarray(quality)
        timely=(1+np.minimum(500.,age)/12.)**(-.40)
        weight=reliability*timely*np.clip(.045/np.maximum(diff,.01),.2,1.)
        robust=norm(np.exp(avg(lfair,weight)))
        power=norm(np.exp(lfair*(1+np.clip(over,0,.18))[:,None]))
        p=norm(.52*robust+.30*avg(power,weight)+.18*avg(fair))
        return p,avg(fair),avg(fair,reliability),avg(fair,timely),np.sqrt(avg((fair-avg(fair)[i])**2)),avg(over)
    a,mean,sharp,late,disp,margin=aggregate(op,ages)
    b,other,s2,t2,spread,_=aggregate(end,recent)
    moved=np.asarray(valid)&(np.abs(np.asarray(op)-np.asarray(end)).max(1)>.0001)
    change=np.clip(axes(b)-axes(a),[-.55,-1.05],[.55,1.05])
    now=axes(a)+change
    return dict(open=axes(a),now=now,common=axes(mean),strong=axes(sharp),late=axes(late),
                recent=axes(t2),sharp=axes(s2),disp=disp,spread=spread,change=change,
                drift=axes(other)-axes(mean),moves=avg(moved),observed=avg(valid),n=cnt,
                margin=margin,age=avg(np.log1p(ages)),stale=avg(np.log1p(recent)),
                prices=avg(op),fav=np.asarray([label_market(r) for r in rows]))
def asian(rows):
    n=len(rows)
    z=np.zeros((n,3));g=np.zeros((n,2));sd=np.zeros((n,3))
    has=np.array([can_blend(r) for r in rows])
    ix=np.nonzero(has)[0]
    for i in range(0,len(ix),400):
        b=ix[i:i+400]
        z[b],g[b],sd[b]=asian_views([rows[j] for j in b])
    return has,z,g,sd
def prematch(rows,ind,game,res):
    m=company(rows)
    h,c,p=game
    has,asian_prob,g,spread=asian(rows)
    # 此处只从目标场初始让球、大小球及水位反推价格环境，禁止用该场赛历盘口。
    total=np.where(has,g[:,0]-.14,2.65).clip(1.4,6.)
    line=np.where(has,g[:,1],0.).clip(-5.,5.)
    deviation=apply(rows,h,c,p,res,line,total)
    form=axes(.52*ind['strength']+.28*ind['dc']+.20*ind['bi'])
    form[:,0]=.57*form[:,0]+.43*logit(np.clip(1-ind['draws'][:,0],.02,.8))
    past=axes(ind['pastline'])
    skill=.64*form+.36*past
    ah=np.where(has[:,None],axes(asian_prob),m['open'])
    return m|dict(ah=ah,has=has,hand=line,total=total,asd=spread,
            dev=deviation,skill=skill,form=form,past=past,score=axes(ind['dc']),low=ind['low'].sum(1),
            typical=h[:,10],pace=h[:,11],neutral=h[:,12],recentdraw=c[:,19],redraw=res[:,1],
            relatives=res[:,8],respeed=res[:,10],history=res[:,11],venue=c[:,2],ageleague=p[:,27],
            women=p[:,28],friendly=p[:,29],cup=p[:,30],depth=np.minimum(40,h[:,13]),
            mid=p[:,15],maindiff=p[:,35],rest=p[:,3].clip(-10,10),ht=p[:,14],
            count=np.array([len(r['ah']) for r in rows]))
def ground_dev(rows):
    with np.load(co.W/'index.npz') as z:
        idx=indexes(z['sid'],np.asarray([r['sid'] for r in rows]))
        assert max(z['at'][idx])<prior('2026-10-01') and np.all(z['goals'][idx]>=0)
        g=z['goals'][idx]
        np.testing.assert_array_equal(z['at'][idx],[r['at'] for r in rows])
    return (np.sign(g[:,1]-g[:,0])+1).astype(int)
def rebaseline(rows):
    h,c,f=f31(rows)
    spec=json.loads((M/'参照31.json').read_text())
    assert spec['until']<prior('2026-10-01')
    p,asia=estimates(spec,rows,h,c,f)
    annotate31(rows,h,f,p)
    for r,a in zip(rows,asia):r['asia']=a.tolist()
def package(key):
    if key=='开发':
        rows=earlier()
    else:
        rows=eligible(read(DATA/'追加赛前.gz' if key=='追加' else D/'全域参照.gz'))
        assert min(r['at'] for r in rows)>='2026-10-01 12:00'
        if key=='追加':rebaseline(rows)
    rows.sort(key=lambda r:(r['at'],r['sid']))
    ids=np.array([r['sid'] for r in rows])
    with np.load(co.W/'independent.npz') as z:
        j=indexes(z['sid'],ids)
        ind={k:z[k][j] for k in z.files if k!='sid'}
    pack=prematch(rows,ind,input_basic(rows),extra(rows))
    if key=='开发':pack['target']=ground_dev(rows)
    pack.update(sid=ids,at=np.array([r['at'] for r in rows]),days=np.array([r['batch'] for r in rows]),
        base=np.array([LABELS.index(r['pick']) if 'pick' in r else -1 for r in rows]),
        unseen=np.array([r.get('unseen',False) for r in rows]),
        baseprob=np.array([r.get('probs',[0.,0.,0.]) for r in rows]))
    assert key=='开发' or ('target' not in pack and min(pack['base'])>=0)
    assert all(np.isfinite(u).all() for u in pack.values() if u.dtype.kind!='U')
    np.savez_compressed(DATA/(key+'输入.npz'),**pack)
    write(DATA/(key+'入选.gz'),rows)
    print(key,len(rows),'有午前明细',sum(pack['observed']>0),'有价格更新',sum(pack['moves']>0),'有亚盘',sum(pack['has']),'过往偏差标准差',pack['dev'].std(0),flush=True)
def load(key):
    with np.load(DATA/(key+'输入.npz')) as z:return dict(z)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        for arg in sys.argv[1:]:package(arg)
