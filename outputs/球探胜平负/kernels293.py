"""Frozen inference kernels for 29.3 / 31.3 / 33. No fitting, network or outcome files."""
import bisect
from collections import defaultdict
from datetime import datetime, timedelta
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import numpy as np
from scipy.special import expit, logit, softmax
import bot152

m = bot152.engine()
CODES = list(m.old.CODES)
TARGET = '281'
BINS = [1.5, 1.8, 2.0, 2.4]
WEIGHTS = '47d51dece9e0cb3bc7f6c502d93a9e52a3c8eb936c64b13b5076ce11e9c8af63'
RATINGS = '1779ec82c0319c4606e275880e776648d76aa4410d7101748b6b9f51ea70985e'


def eligible(d):
    valid=m.valid(d['opening']);pairs=m.valid(d['price'])
    assert valid.sum(1).min()>=5 and len(CODES)==len(set(CODES))
    assert np.array_equal(pairs,d['age']>0) and np.array_equal(valid,d['minutes']>0)
    assert not np.any(pairs&~valid) and (d['age']<=1440).all()
    left=np.array([(datetime.fromisoformat(a)-datetime.fromisoformat(day+' 12:00')).total_seconds()/60 for a,day in zip(d['at'],d['day'])])
    assert (left>=0).all() and not np.any(valid&(d['minutes']<=left[:,None]))
    assert not np.any(pairs&(d['minutes']<left[:,None]+d['age']))
    assert len(set(d['sid']))==len(d['sid']) and np.isfinite(d['x']).all() and d['x'].shape[1]==59
    return pairs.sum(1)>=3


def normalized(d):
    ok=m.valid(d['opening']);paired=m.valid(d['price'])&ok
    def implied(a,mask):
        x=1/np.where(mask[:,:,None],a,1.)
        return x/x.sum(2,keepdims=True)
    q=implied(d['opening'],ok)
    avg=(q*ok[:,:,None]).sum(1)/ok.sum(1)[:,None]
    diff=(implied(d['price'],paired)-q)*paired[:,:,None]
    matched=paired.sum(1)
    updated=avg+diff.sum(1)/matched.clip(1)[:,None]*(matched>=3)[:,None]
    return q,ok,avg,norm(updated),diff,paired


def norm(x):
    x=np.asarray(x,dtype='f8').clip(1e-8)
    assert np.isfinite(x).all()
    return x/x.sum(1,keepdims=True)


def market(d):
    z=m.base.design(d['p'],d['opening'])
    return {k:z[k] for k in ['m','f','low','unique','team']}


def band(z):return np.digitize(z['low'],BINS)


def role29(p,order):
    return np.take_along_axis(p,order,axis=1)


def panel29(d):
    eligible(d);n=len(d['sid'])
    qb,valid,op,pm,changes,pairs=normalized(d)
    team,under,h=d['team29']
    z=market(dict(d,p=team));group=band(z)
    fav=np.where(z['unique'],z['f'],-1)
    # For tied prices and the rare draw favourite, use the shorter-priced team for orientation only.
    price=d['opening'].sum(1)/valid.sum(1)[:,None]
    side=(price[:,0]>price[:,2]).astype(int)*2
    order=np.column_stack([side,np.ones(n,int),2-side])
    a=role29(op,order);p=role29(pm,order);t=role29(team,order)
    m0=valid.sum(1);n0=pairs.sum(1)
    sd=(((qb-op[:,None])**2*valid[:,:,None]).sum(1)/m0[:,None])**.5
    votes=np.sign(changes)*(abs(changes)>.001)
    rel=votes.sum(1)/n0.clip(1)[:,None]
    v=role29(rel,order)*(n0>=3)[:,None]
    scale=role29(sd,order)
    spread=abs(price[:,0]-price[:,2])
    move=p-a
    venue=1-side
    common=np.column_stack([np.log(p),side==0,m0,n0,np.log1p(spread),scale,move,v,
        v*abs(move),np.eye(5)[group],(group==2)[:,None]*move, d['x'][:,12]])
    delta=t-p
    team_vars=np.column_stack([delta,delta*abs(delta),under,h[:,1],h[:,4],h[:,6],h[:,29:35],
        d['x'][:,[10,11,36,37,46,48,49,57]],delta*v,delta*move,
        (group==2)[:,None]*delta,venue*d['x'][:,0],(under-.5)*t[:,1]])
    assert np.isfinite(common).all() and np.isfinite(team_vars).all()
    return dict(plain=common,rich=np.column_stack([common,team_vars]),order=order,pm=pm,team=team,under=under,
         f=fav,g=group,low=z['low'],n=m0,pairs=n0,day=d['day'],at=d['at'],sid=d['sid'])


def use_heads(q,params,which):
    offset=logit(priors(q));out=[]
    for j,v in enumerate(params):
        x=((q[which]-v['mu'])/v['sd']).clip(-4,4)
        out.append(expit(offset[:,j]+np.column_stack([np.ones(len(x)),x])@v['w']))
    risk,draw=out
    return role29(np.column_stack([1-risk,risk*draw,risk*(1-draw)]),q['order'])


def priors(q):
    p=role29(q['pm'],q['order'])
    return np.column_stack([1-p[:,0],p[:,1]/(p[:,1]+p[:,2])]).clip(.001,.999)


def values(q,par,source='pr'):
    draw,cold,keep=par
    n=len(q['f']);i=np.arange(n);score=q[source].copy()
    good=np.isin(q['f'],[0,2])
    score[:,1]*=draw
    score[i[good],2-q['f'][good]]*=cold
    score[i,q['old']]+=keep
    return score


def club(c,t):
    if c is None:return (0.,)*10
    gap=t-c[0]
    assert gap>=0
    slow=2**(-gap/370);mid=2**(-gap/150);fast=2**(-gap/49)
    return (c[1]*slow,c[2]*mid,c[3]*slow,c[4]*fast,*(v*mid for v in c[5:]))


def context(state,r):
    teams,leagues=state
    t,l,h,a,neutral=r[:5]
    x=club(teams.get((l,h)),t);y=club(teams.get((l,a)),t)
    last,n,adv,draw=leagues.get(l,(t,0.,0.,0.))
    decay=2**(-(t-last)/240)
    n*=decay; adv*=decay; draw*=decay
    home=(adv+8)/(n+35)
    tie=(draw+9)/(n+36)
    diff=x[0]-y[0]+(0 if neutral else home+x[2]+y[2])
    u=math.exp(.5*diff);v=2*tie/(1-tie)*math.exp(x[1]+y[1])
    den=u+v+1/u
    return x,y,(n,adv,draw),(u/den,v/den,1/u/den),diff


def query(state,r):
    x,y,(n,adv,dr),p,diff=context(state,r)
    def form(c):
        return [*c[:4],math.log1p(c[4]),*[(v+base)/(c[4]+6) for v,base in zip(c[5:],[.48,.72,2.8,8.,8.])]]
    a,b=form(x),form(y)
    goals=(a[8]+b[9]+a[9]+b[8])*.5
    return [*p,diff,abs(diff),math.log1p(n),(dr+9)/(n+36),*a,*b,
            x[3]-y[3],x[1]+y[1],abs(x[0]-y[0]),a[5]*b[5],a[6]*b[6],a[7]*b[7],goals,abs(a[8]+b[9]-a[9]-b[8])]


def times(at):
    return (np.asarray(at,dtype='datetime64[m]').astype('int64')/1440).tolist()


def matrix(x,form):
    assert x.shape==(len(form),59)
    # Original 59 columns contain match results history, rest periods and competition indicators only.
    return np.column_stack([x,form,form[:,3]-x[:,0]/200,form[:,1]-x[:,10],form[:,33]-x[:,20]]).astype('f4')


def canonical(t):
    return {'瓦拉多利德':'巴拉多利德','巴黎圣日耳曼':'巴黎圣日尔曼','巴黎足球会':'巴黎FC','艾尔切':'埃尔切'}.get(t,t)


def dt(v):
    t=datetime.fromisoformat(str(v))
    return (t if t.tzinfo else t.replace(tzinfo=m.ZONE)).astimezone(m.ZONE)


def technical(d):
    by=defaultdict(list)
    for r in weights()['events']:
        for i,side in enumerate(['home','away']):
            by[r['lg'],canonical(r[side])].append((r['at'],r['sid'],r['v'][i],r['v'][1-i]))
    size=len(d['at'])
    x=np.full((size,2,9),np.nan)
    x[:,:,[0,1]]=0
    lag=np.full((size,2),'',dtype='<U16')
    for j,(sid,at,row) in enumerate(zip(d['sid'],d['at'],d['info'])):
        low=(dt(at)-timedelta(days=180)).strftime('%Y-%m-%d %H:%M')
        cut=m.cutoff(at)
        for i in (0,1):
            a=by[str(row[3]),canonical(str(row[1+i]))]
            k=bisect.bisect_right(a,(cut,10**12))
            cur=[v for v in a[max(0,k-8):k] if v[0]>=low]
            if len(cur)<2:continue
            assert all(v[0]<=cut and v[1]!=sid for v in cur)
            lag[j,i]=cur[-1][0]
            q=np.array([[v[2],v[3]] for v in cur],float)
            ev=q[np.isfinite(q[:,0,2])]
            x[j,i,:6]=[len(cur),len(ev),*q[:,:,1].mean(0),*(q[:,:,1].sum(0)/np.maximum(1.,q[:,:,0].sum(0)))]
            if len(ev)>=2:
                x[j,i,6:]=[*ev[:,:,2].mean(0),ev[:,0,3].mean()]
    return x,lag


def assemble(d,timing=True):
    z=market(d)
    w=z['m']
    p,x,t,o=d['p'],d['x'],d['tech'],d['opening']
    ok=m.valid(o)
    h=d['minutes']
    if h.shape!=ok.shape or np.any((h>0)!=ok) or not np.isfinite(h).all() or (h<0).any():
        raise ValueError('初赔与时点不匹配')
    count=ok.sum(1)
    inv=1/np.where(ok[:,:,None],o,1.)
    book=inv/inv.sum(2,keepdims=True)
    delta=(book-w[:,None,:])*ok[:,:,None]
    sd=np.sqrt(np.sum(delta**2,1)/count[:,None])
    # Average ties. The kernel works within a match, not across the prediction batch.
    later=((h[:,None,:]<h[:,:,None])&ok[:,None,:]).sum(2)
    first=np.where(ok,h,np.inf).min(1)
    span=np.log1p((h.max(1)-first)/60)
    age=np.log1p(first/60)
    def weighted(kernel):
        weights=ok*kernel
        return w+(delta*weights[:,:,None]).sum(1)/weights.sum(1)[:,None]
    recent=weighted(np.exp(-later/.65))
    clock=weighted(np.exp(-np.maximum(h-first[:,None],0)/720.))
    def split(a):
        return logit(a[:,1]),np.log(a[:,0]/a[:,2])
    dm,sm=split(w)
    dp,sp=split(p)
    dl,sl=split(recent)
    dc,sc=split(clock)
    # Overround, home advantage and differences in team histories.
    side=np.where(w[:,0]>=w[:,2],1.,-1.)
    enough=t[:,:,0].min(1)>=2
    quality=np.where(enough,t[:,0,2]-t[:,0,3]-t[:,1,2]+t[:,1,3],0.)
    volume=np.where(enough,t[:,:,2:4].sum((1,2))*.5-2.7,0.)
    margin=((inv.sum(2)-1)*ok).sum(1)/count
    common=[count,margin,x[:,12],x[:,13],x[:,57],enough]
    draw=[dm,dp-dm,abs(sm),abs(sp)-abs(sm),sd[:,1],sd[:,0]+sd[:,2],*common,
          x[:,10],x[:,11],x[:,20],x[:,36],x[:,37],x[:,46],x[:,47],x[:,48],volume,abs(quality)]
    win=[sm,sp-sm,np.tanh(sm),side,sd[:,0]-sd[:,2],*common,x[:,0],x[:,2],x[:,6],x[:,18],
         x[:,27],x[:,31],x[:,41],x[:,45],x[:,52],quality,side*margin]
    if timing:
        dd=dl-dm
        sw=sl-sm
        draw.extend([dd,dc-dm,age,span,dd*span,abs(sl)-abs(sm),dd*dm])
        win.extend([sw,sc-sm,sw*age,sw*span,sw*abs(sm),sm*span,side*age])
    # Partial pooling: keep all-market coefficients and shrink band-specific departures.
    bands=np.eye(5)[band(z)]
    for design,signal in [(draw,[dm,dp-dm,x[:,20]]),(win,[side,sm,sp-sm])]:
        design.extend([bands]+[v[:,None]*bands for v in signal])
    # The late-company quotation is still its first quote. Never use in-play/closing prices.
    mu_d,mu_s=(.25*dm+.75*dl,.10*sm+.90*sl) if timing else (dm,sm)
    a,b=np.column_stack(draw),np.column_stack(win)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return dict(D=a,H=b,d=mu_d,h=mu_s)


def evaluate(a,model):
    out=[]
    for k in ('D','H'):
        b=model[k]
        X=np.clip((a[k]-b['mu'])/b['sd'],-4.,4.)
        out.append(expit(a[k.lower()]+b['coef'][0]+X@b['coef'][1:]))
    return np.column_stack(out)


def combine(heads):
    draw,home=heads.T
    return np.column_stack([(1-draw)*home,draw,(1-draw)*(1-home)])


def choose(z,prob,rule):
    """A cost-sensitive decision, distinct from the unmodified probabilities."""
    n=len(prob)
    f=z['f']
    raw=prob.copy()
    # Prefer draws only with positive evidence of a draw, assessed out of sample.
    raw[:,1]+=rule['boost']*expit((prob[:,1]-rule['center'])/.025)
    alt=(raw-2*np.eye(3)[f]).argmax(1)
    i=np.arange(n)
    market_gap=z['m'][i,f]-z['m'][i,alt]
    cost=raw[i,f]-raw[i,alt]-rule['alpha']*market_gap
    if 'cuts' not in rule:return cost
    return np.where(z['unique'],np.where(cost<np.array(rule['cuts'])[band(z)],alt,f),raw.argmax(1))


def update(d,prob,scale):
    ok=m.valid(d['price'])&m.valid(d['opening'])&(d['age']>0)&(d['age']<=1440)
    use=ok.sum(1)>=3
    weight=ok/(1+d['age']/360)**.65
    def fair(o):
        inv=1/np.where(ok[:,:,None],o,1.)
        return inv/inv.sum(2,keepdims=True)
    current=fair(d['price'])
    initial=fair(d['opening'])
    def mean(v):
        return (weight[:,:,None]*v).sum(1)/np.maximum(1e-8,weight.sum(1))[:,None]
    def center(v):
        return v-v.mean(1,keepdims=True)
    # Cap individual outliers relative to the starting odds of that same company.
    mv=mean(np.clip(center(np.log(current/initial)),-.65,.65))
    consensus=mean(current)
    shift=.45*mv+.55*center(np.log(np.clip(consensus,.001,1)/prob))
    updated=prob.copy()
    updated[use]=softmax(np.log(prob[use])+scale*shift[use],axis=1)
    return updated,use


def inv(x,mask):
    v=1/np.where(mask[:,:,None],x,1.)
    return v/v.sum(2,keepdims=True)


def panel(d):
    eligible(d)
    assert CODES[0]==TARGET
    # Both the opening and the latest target quote are absent from fair probability estimation.
    op,pr=d['opening'][:,1:],d['price'][:,1:]
    ok=(op>1).all(2);pre=(pr>1).all(2)
    n=ok.sum(1);pairs=pre.sum(1)
    assert min(n)>=4
    p0=inv(op,ok);p1=inv(pr,pre)
    def pool(x):return (x*ok[:,:,None]).sum(1)/n[:,None]
    avg=pool(p0)
    last=np.where(pre[:,:,None],p1,p0)
    pm=pool(last);sd=np.sqrt(pool((last-pm[:,None])**2))
    delta=pm-avg
    move=(p1-p0)*pre[:,:,None]
    votes=(np.sign(move)*(abs(move)>.002)).sum(1)/pairs.clip(1)[:,None]
    # Wide and narrow price updates are distinguished even with a similar net change.
    churn=np.abs(move).sum(1)/pairs.clip(1)[:,None]
    reliability=np.where(pre,2.**(-d['age'][:,1:]/480.),0)
    fresh=(move*reliability[:,:,None]).sum(1)/n[:,None]
    price=op.sum(1)/n[:,None]
    order=(price[:,0]>price[:,2]).astype(int)*2
    idx=np.column_stack([order,np.ones(len(n),int),2-order])
    team,under=d['team30']
    role=lambda a:role29(a,idx)
    p=role(pm);t=role(team)
    pf=price.min(1);tier=np.digitize(pf,[1.5,1.8,2.,2.4])
    common=np.column_stack([np.log(p),role(delta),role(votes),role(churn),role(sd),role(fresh),order,
                 n,pairs,np.eye(5)[tier],(tier==2)[:,None]*role(delta),p[:,1]*abs(p[:,0]-p[:,2])])
    residual=t-p
    rich=np.column_stack([common,residual,abs(residual),residual*role(votes),under,under*p[:,1],
                 residual*(tier==2)[:,None],t[:,1]*under])
    z=market(dict(d,p=pm))
    return dict(sid=d['sid'],day=d['day'],at=d['at'],lg=d['info'][:,3],order=idx,plain=common,rich=rich,
        team=team,under=under,pm=pm,spread=sd,votes=votes,move=delta,peer_low=pf,peer_band=tier,
        quote=d['price'][:,0],age=d['age'][:,0],pairs=pairs,n=m.valid(d['opening']).sum(1),
        f=np.where(z['unique'],z['f'],-1),low=z['low'],g=band(z))


def prepare(d):
    eligible(d)
    a=d['age'];valid=d['minutes']>0
    op=inv(d['opening'],valid)
    pr=inv(d['price'],a>0)
    return op,pr,valid,*d['team30']


def features(d,prep,j=None):
    op,pr,valid,team,under=prep
    ok=valid.copy()
    if j is not None:ok[:,j]=False
    age=d['age']
    fresh=ok&(age>0)&(age<=180)
    n=ok.sum(1);k=fresh.sum(1)
    assert min(n)>=4
    w=np.where(fresh,2**(-age/120),0.)
    avg=(op*ok[:,:,None]).sum(1)/n[:,None]
    # Smooth the recent consensus towards the opening panel when few quotes are current.
    recent=(pr*w[:,:,None]).sum(1)
    pm=(recent+1.5*avg)/(w.sum(1)+1.5)[:,None]
    dev=pr-pm[:,None]
    sd=np.sqrt((dev**2*w[:,:,None]).sum(1)/w.sum(1).clip(.1)[:,None])
    votes=(np.sign(pr-op)*(abs(pr-op)>.002)*fresh[:,:,None]).sum(1)/k.clip(1)[:,None]
    opening=(d['opening']*ok[:,:,None]).sum(1)/n[:,None]
    f=2*(opening[:,0]>opening[:,2]).astype(int)
    idx=np.column_stack([f,np.ones(len(f),int),2-f])
    role=lambda a:role29(a,idx)
    t,p,move=role(team),role(pm),role(pm-avg)
    diff=t-p
    gap=p[:,0]-p[:,2]
    band=np.digitize(opening.min(1),[1.5,1.8,2.,2.4])
    x=np.column_stack([np.log(p),gap,gap**2,abs(gap),f,n,k,np.eye(5)[band],role(sd),role(votes),move,
          role(votes)*abs(move),diff,abs(diff),under,t[:,1]*under,diff*role(votes),gap*diff[:,1],diff*(band==2)[:,None],
          (t[:,0]-t[:,2])*gap,p[:,1]*abs(gap),t[:,1]*abs(gap)])
    out=dict(pm=pm,rich=x,order=idx,band=band,k=k)
    if j is not None:
        out['backup']=np.where(fresh[:,:,None],d['price'],0.).max(1)
        out['disp']=sd
        out['change']=pm-avg
        out['votes']=votes
    return out


def binary_probs(q,fit):
    x=((q['rich']-fit['center'])/fit['scale']).clip(-4,4)
    x=np.column_stack([np.ones(len(x)),x])
    p=role29(q['pm'],q['order'])
    p[:,1:]=expit(logit(p[:,1:])+x@np.array(fit['heads']).T)
    p[:,0]=(1-p[:,1:].sum(1)).clip(.01)
    return role29(p/p.sum(1)[:,None],q['order'])


def ranking(p,q,params):
    draw,cold,adj=params
    z=p+adj*(p-q['pm'])
    return decision(q,z,(draw,cold))


def decision(q,p,params):
    draw,away=params
    s=p.copy();i=np.arange(len(s))
    s[:,1]*=draw
    s[i,q['order'][:,2]]*=away
    return s.argmax(1)


def ridge_score(x,obj):
    z=((x-obj['center'])/obj['scale']).clip(-4,4)
    return obj['beta'][0]+z@np.asarray(obj['beta'][1:])


def calibrated(x,p,fit):
    return expit(logit(p.clip(.005,.995))+ridge_score(x,fit))


def predict_outcomes(z,w):
    probs=np.column_stack([calibrated(z['x'],z['base'][:,j],w[j]) for j in range(3)])
    return role29(probs/probs.sum(1)[:,None],z['order'])


def load_data(name, checksum):
    payload = Path(__file__).with_name(name).read_bytes()
    if sha256(payload).hexdigest() != checksum:
        raise ValueError("组合模型数据校验失败 " + name)
    return json.loads(gzip.decompress(payload))


@lru_cache(maxsize=1)
def weights():
    w = load_data('weights293.json.gz', WEIGHTS)
    if w['codes'] != CODES or w['w19']['时序']['companies'] != CODES:
        raise ValueError("初赔公司顺序与模型不符")
    return w


@lru_cache(maxsize=1)
def ratings():
    data = load_data('ratings293.json.gz', RATINGS)
    return ({(lg, team): v for lg, team, v in data['teams']}, data['leagues']), data['last']


def form_at(d):
    state, last = ratings()
    ts = times(d['at'])
    if min(ts) < last + 32/24:
        raise ValueError("不能用当前球队状态回填历史比赛")
    return np.array([query(state, (tm, lg, h, a, d['x'][i,12]))
                     for i,(tm,(_,h,a,lg)) in enumerate(zip(ts,d['info'],strict=True))],dtype='f4')


@lru_cache(maxsize=2)
def forests(month):
    out = []
    for roots, nodes in weights()['trees'][month]:
        feat, cut, left, right, leaf = np.array(nodes).T
        out.append((np.array(roots),feat.astype(int),cut,left.astype(int),right.astype(int),leaf))
    return out


def goals(x, month):
    # All exported splits are numeric <= with no missing values. Leaves point to themselves.
    if not np.isfinite(x).all():
        raise ValueError("球队实力输入存在缺失")
    heads = []
    for roots, feat, cut, left, right, leaf in forests(month):
        result = []
        for start in range(0,len(x),512):
            block = x[start:start+512]
            idx = np.broadcast_to(roots,(len(block),len(roots)))
            for _ in range(6):
                values = block[np.arange(len(block))[:,None],feat[idx]]
                idx = np.where(values <= cut[idx],left[idx],right[idx])
            if not np.array_equal(idx, left[idx]):
                raise ValueError("球队模型树深超出范围")
            result.append(expit(leaf[idx].sum(1)))
        heads.append(np.concatenate(result))
    home, draw, under = heads
    return np.column_stack([(1-draw)*home,draw,(1-draw)*(1-home)]),under


def baseline19(d,w):
    base = w['w19']
    p = combine(evaluate(assemble(d,base['时序']['timing']),base['时序']['heads']))
    p, use = update(d,p,base['午前']['scale'])
    z = market(d)
    first = np.full(len(use),-1,int)
    # Locked 19 rolling margins. After the last observation use all preceding archived margins.
    for name, mask in [('时序',~use),('午前',use)]:
        cuts = w['cuts'][name]
        for day in np.unique(d['day'][mask]):
            ix = mask & (d['day']==day)
            rule = dict(base[name]['rule'],cuts=cuts.get(day,cuts['2026-12-16']))
            first[ix] = choose({k:v[ix] for k,v in z.items()},p[ix],rule)
    return first


def estimate(d, form):
    w = weights()
    d = dict(d)
    eligible(d)
    d['p'] = m.bot12.from_matrix(d['x'])[0]
    d['tech'],_ = technical(d)
    x = matrix(d['x'], form)
    d['team29'] = (*goals(x,'2026-10-01'),form)
    d['team30'] = goals(x,'2026-03-01')
    q = panel29(d)
    q.update(old=baseline19(d,w),pr=use_heads(q,w['params29'],'rich'))
    tip = values(q,w['route']).argmax(1)
    team = values(q,w['route'],'team').argmax(1)
    i = np.arange(len(tip))
    endorsed = (tip==team)&(tip!=q['f'])&(q['pr'][i,tip]>q['pm'][i,tip])
    first = np.where(endorsed,tip,q['old'])
    a = panel(d)
    spec = features(d,prepare(d))
    p31 = binary_probs(spec,w['fit31'])
    pick31 = ranking(p31,spec,w['rank31'])
    p30 = use_heads(a,w['fair'],'rich')
    z = design33(a,spec,p30,p31)
    p33 = predict_outcomes(z,w['heads33'])
    pick33 = decision(z,p33,w['rule33'])
    for p in (q['pr'],p31,p33):
        if not np.isfinite(p).all() or np.min(p)<0 or not np.allclose(p.sum(1),1):
            raise ValueError('模型概率异常')
    return dict(first=first,prev=q['old'],p=q['pr'],fav=q['f'],p31=p31,p33=p33,
                pick31=pick31,pick33=pick33,pairs=q['pairs'])

def design33(a,q,p30,p31):
    pbase=.45*p30+.30*p31+.25*q['pm']
    order=q['order']
    role=lambda p:role29(p,order)
    pm=role(q['pm']);team=role(a['team'])
    favgap=pm[:,0]-pm[:,2]
    shift=role(p31-p30)
    x=np.column_stack([pm,role(p30),role(p31),shift,team-pm,role(a['votes']),role(a['spread']),
        q['k'],q['band'],a['under'],favgap*favgap,favgap*a['under'],abs(team-pm),
        (q['band']==2)[:,None]*shift,order[:,0],role(a['move'])])
    return dict(x=x,base=role(pbase),order=order,f=a['f'],day=a["day"])
