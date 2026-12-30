"""57L inference. Fitted parameters frozen 2026-12-20. Inputs stop at the noon cutoff."""
from collections import defaultdict, deque
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
import gzip,json
import numpy as np
import pandas as pd
from scipy.special import softmax,expit
from league188 import LEAGUES
ROOT=Path(__file__).resolve().parent
K=['55C','56H','56I']
P=['盲胜','盲平','盲负']
cols=['sid','at','lg','home','away','neutral']
C=['281', '115', '177', '545', '1017', '82', '104', '255', '386', '80', '16', '474', '90', '18', '976', '665', '482', '1047', '1377', '800', '659', '843', '1370', '1229']
ALIASES={'瓦拉多利德': '巴拉多利德', '巴黎圣日耳曼': '巴黎圣日尔曼', '巴黎足球会': '巴黎FC', '艾尔切': '埃尔切', '毕尔巴鄂': '毕尔巴鄂竞技', '马竞': '马德里竞技', '曼联': '曼彻斯特联', '曼城': '曼彻斯特城'}

def canonical_team(team):
    team=str(team).strip()
    return ALIASES.get(team,team)

@lru_cache(maxsize=1)
def weights():
    with np.load(ROOT/'weights57.npz',allow_pickle=False) as w:
        return dict(w)

@lru_cache(maxsize=1)
def history():
    rows={}
    for file in [ROOT/'data/history.jsonl.gz',ROOT/'scores57.gz']:
        with gzip.open(file) as f:
            for row in map(json.loads,f):
                if row['lg'] in LEAGUES:
                    rows[row['sid']]=row
    return list(rows.values())

def valid(q):return len(q)>=3 and min(q[:3])>1 and max(q[:3])<=1000 and .93<=sum(1/v for v in q[:3])<=1.4

def inputs(r):
 noon=r['day']+' 12:00'
 cutoff=min(noon,r.get('forecast_at',noon),r.get('eu_fetched',noon)[:19].replace('T',' '))
 o,p=np.zeros((2,len(C),3));age=np.zeros(len(C))
 for j,k in enumerate(C):
  v=r['eu'].get(k)
  if not v or not valid(v) or not v[3] or v[3]>=cutoff[:16]:continue
  o[j]=v[:3]
  w=r.get('pre',{}).get(k)
  if w and valid(w) and w[3] and v[3]<=w[3]<cutoff[:16]:
   a=(datetime.fromisoformat(noon)-datetime.fromisoformat(w[3])).total_seconds()/60
   if 0<a<=1440:p[j]=w[:3];age[j]=a
 return o,p,age

def markets(o,p,age):
 valid=o[:,:,0]>1
 assert valid.sum(1).min()>=5
 avg=o.sum(1)/valid.sum(1)[:,None]
 f=avg.argmin(1)
 f[(np.abs(avg-avg.min(1,keepdims=True))<1e-6).sum(1)>1]=-1
 def probs(a):
  inv=1/np.maximum(a,1)
  return inv/inv.sum(2,keepdims=True)
 a=probs(o)
 def pool(q,w):return (q*w[:,:,None]).sum(1)/w.sum(1)[:,None]
 op=pool(a,valid)
 moved=(p[:,:,0]>1)&valid&(age>0)&(age<=1440)
 b=np.where(moved[:,:,None],probs(p),a)
 w=valid*(.18+moved*np.exp2(-age/900))
 mid=pool(b,w)
 shift=b-a
 feat=np.column_stack([op,mid-op,pool(abs(shift),valid),pool((b-mid[:,None])**2,valid)**.5,
    moved.sum(1)/valid.sum(1),valid.sum(1),mid.min(1),mid.max(1),
    ((b[:,:6]-mid[:,None])*moved[:,:6,None]).reshape(len(a),-1)])
 return op,mid,feat,f,avg.min(1)

def axis(x):
    return np.where((x.fav==2).to_numpy()[:,None],[2,1,0],[0,1,2])

def roles(x,a):
    return np.take_along_axis(np.asarray(a),axis(x),axis=1)

def focus(x):return x.low.between(1.8,2.4,inclusive='left').values

def bands(x):
    return np.searchsorted([1.5,1.8,2,2.4],x.low.values,side='right')

def make56(x):
    p=roles(x,x[['融合胜','融合平','融合负']].values)
    b=roles(x,x[['比分胜','比分平','比分负']].values)
    vote=(axis(x)==x['55C'].values[:,None]).astype(float)
    age=np.where(x.age.between(1,1440),np.exp2(-x.age.values/600),0.)
    X=np.c_[p,b,p-b,abs(b-p),vote,x.fav==2,x.neutral,age,p[:,1]/(1-p[:,0]),np.eye(5)[bands(x)]]
    return p,X

def features(x):
    p=x[['融合胜','融合平','融合负']].values
    b=x[P].values
    seq=x[['比分胜','比分平','比分负']].values
    return p,np.c_[np.ones(len(x)),p,seq,x.neutral],np.c_[b,x.g48,np.log1p(x.g47)/4,x.g53/(3+x.g53)]

def agree(x):return (x[K].values==x[['56H']].values).all(1)

@lru_cache(None)
def ordinal(s):return datetime.fromisoformat(s[:10]).toordinal()

@lru_cache(None)
def canon(s):return canonical_team(s)

@lru_cache(None)
def name(s):return canonical_team(s)

@lru_cache(None)
def ord57(s):return datetime.fromisoformat(s).toordinal()

def buildseq(target,extra=()):
    records={b['sid']:b for b in history()}
    for b in extra:
        if b['lg'] in LEAGUES:records.setdefault(b['sid'],b)
    hist=sorted(records.values(),key=lambda b:(b['at'],b['sid']))
    queries=[(r['day'],i,r) for i,r in enumerate(target[['sid','day','at','lg','home','away','neutral']].to_dict('records'))]
    queries.sort(key=lambda t:t[0])
    n=len(queries);H=np.zeros((n,2,12,10),np.float32);env=np.zeros((n,7),np.float32)
    meta=[];idx=np.zeros(len(target),int)
    form=defaultdict(lambda:deque(maxlen=12));league=defaultdict(lambda:np.zeros(4));elo=defaultdict(float);j=0
    def keys(b):return [(b['lg'],canon(b[s])) for s in ('home','away')]
    for i,(day,k,r) in enumerate(queries):
        cut=(datetime.fromisoformat(day+' 12:00')-timedelta(hours=48)).isoformat(' ',timespec='minutes')
        while j<len(hist) and hist[j]['at']<cut:
            b=hist[j];j+=1
            u,v=b['hg'],b['ag'];d=ordinal(b['at'][:10]);teams=keys(b)
            adv=1-b.get('neutral',0);gap=elo[teams[0]]-elo[teams[1]]+.26*adv
            delta=max(-3,min(3,u-v))-gap
            league[b['lg']]*=.992
            league[b['lg']]+=np.array([1,min(7,u+v),u==v,max(-3,min(3,u-v))])
            for l,(a,c) in enumerate([(u,v),(v,u)]):
                sg=1-2*l
                form[teams[l]].append((d,[1,min(a,5)/2,min(c,5)/2,sg*adv,float(a==c),sg*delta/2,elo[teams[1-l]],sg*gap/2]))
            for l in (0,1):elo[teams[l]]+=.065*(1-2*l)*delta
        t=ordinal(r['at'][:10]);a,b=keys(r);count,total,draw,adv=league[r['lg']]
        env[i]=[elo[a],elo[b],elo[a]-elo[b],1-r.get('neutral',0),(total-2.7*count)/(40+count),(draw-.26*count)*4/(40+count),(adv-.26*count)/(40+count)]
        for l,team in enumerate((a,b)):
            for m,(before,feat) in enumerate(reversed(form[team])):
                age=t-before
                if age>365:break
                H[i,l,11-m]=[*feat,min(age/75,3),2**(-age/36)]
        if k<0:meta.append([i,r['at'],r['sid'],r['hg'],r['ag']])
        else:idx[k]=i
    return H[idx],env[idx]

def graph(target,extra=()):
    records={b['sid']:b for b in history()}
    for b in extra:
        if b['lg'] in LEAGUES:records.setdefault(b['sid'],b)
    hist=sorted(records.values(),key=lambda b:(b['at'],b['sid']))
    queries=[(b['day'],b,1) for b in target[cols+['day']].to_dict('records')]
    games=defaultdict(lambda:deque(maxlen=36));lg=defaultdict(lambda:deque(maxlen=220))
    dates=defaultdict(lambda:deque(maxlen=12));out=[];j=0
    def sides(r):return [(r['lg'],name(r[k])) for k in ('home','away')]
    for day,b,flag in sorted(queries,key=lambda x:x[0]):
        cut=str(datetime.fromisoformat(day+' 12:00')-timedelta(hours=48))[:16]
        while j<len(hist) and hist[j]['at']<cut:
            r=hist[j];j+=1
            d=ord57(r['at'][:10]);a,c=sides(r);i,k=r['hg'],r['ag']
            lg[r['lg']].append((i==k,i+k<=2,i-k))
            for side,opp,g,f,v in [(a,c,i,k,1),(c,a,k,i,-1)]:
                dates[side[1]].append(d)
                games[side].append((d,opp,v*(1-r['neutral']),min(4,g),min(4,f)))
        t=ord57(b['at'][:10]);a,c=sides(b);pool=lg[b['lg']]
        adv=1-b['neutral']
        x=[adv,len(pool),*[(sum(z)+p*30)/(len(pool)+30) for z,p in zip(zip(*pool) if pool else [[],[],[]],[.26,.49,.27])]]
        maps=[]
        for team,venue in [(a,1),(c,-1)]:
            last=[t-d for d in dates[team[1]] if 0<t-d<=35]
            x.extend([min(last or [36]),sum(u<=10 for u in last),len(last)])
            matches=[r for r in games[team] if t-r[0]<=365]
            mp={}
            for d,o,v,i,k in matches:mp[o]=(d,v,i,k)
            maps.append(mp)
            for group in [matches, [m for m in matches if m[2]==venue],matches[-6:]]:
                n=len(group);x.extend([n,sum(i-k for d,o,v,i,k in group)/(n+4),sum(i+k-2.6 for d,o,v,i,k in group)/(n+6),sum(i==k for d,o,v,i,k in group)/(n+5),sum(i==0 for d,o,v,i,k in group)/(n+6),sum(k==0 for d,o,v,i,k in group)/(n+6)])
        rows=[]
        for o in sorted(maps[0].keys()&maps[1].keys()):
            d,v,i,k=maps[0][o];e,w,l,m=maps[1][o]
            weight=2**(-(2*t-d-e+abs(d-e))/300)
            rows.append((weight,i-k-l+m-.27*(v-w),i-l,k-m,(i==k)+(l==m),i+k+l+m-5.2,v==w))
        for group in [rows,[r for r in rows if r[-1]]]:
            n=sum(r[0] for r in group)
            x.extend([n,*[sum(r[0]*r[i] for r in group)/(n+3) for i in range(1,6)]])
        out.append([b['sid'],b['at'],day,flag,-1 if flag else 1-int(b['hg']>b['ag'])+int(b['hg']<b['ag']),*x])
    return pd.DataFrame(out,columns=['sid','at','day','target','y']+['g'+str(i) for i in range(len(x))])

def evidence55(x,arr,z):
    op,mid,M,_,_=markets(*arr)
    a,b,g=z[:,:3],z[:,3:6],z[:,6:]
    q=roles(x,mid)
    s=roles(x,op)
    y=roles(x,(a+b)*.5)
    assert np.allclose(y.sum(1),1,atol=1e-5)
    relative=(g[:,0]-g[:,1])*np.where(x.fav==2,-1,1)
    v=np.c_[q,s,q-s,y,y-q,y*s,y[:,1]/(1-y[:,0]),M[:,6:14],x.fav==2,relative,g.sum(1),np.abs(relative),g.prod(1),x.neutral]
    return q,v,y

def neural(H,E,w):
    def layer(a,k):
        return a@w[k+'.weight'].T+w[k+'.bias']
    def silu(a):
        return a*expit(a)
    v=layer(silu(layer(H,'event.0')),'event.2')
    att=softmax(np.where(H[:,:,:,0:1]==0,-1e4,layer(v,'score')),axis=2)
    a,b=(att.swapaxes(2,3)@(v*H[:,:,:,0:1])).reshape(len(H),2,-1).transpose(1,0,2)
    y=silu(layer(silu(layer(np.c_[a,b,a-b,E],'join.0')),'join.3'))
    g=softmax(layer(y,'grid'),axis=1).reshape(-1,6,6)
    return np.c_[softmax(layer(y,'direct'),axis=1),np.tril(g,-1).sum((1,2)),
                 np.trace(g,axis1=1,axis2=2),np.triu(g,1).sum((1,2)),np.exp(layer(y,'goals'))]

def blind(x,w):
    a=x.filter(regex='^g').values
    logits=(a-w['bMean'])/w['bStd']@w['bCoef'].T+w['bBias']
    z=np.tile(w['gbBias'],(len(a),1))
    for j,tree in enumerate(w['tree']):
        node=tree[np.zeros(len(a),int)]
        while not node['is_leaf'].all():
            nxt=np.where(a[np.arange(len(a)),node['feature_idx']]<=node['num_threshold'],node['left'],node['right'])
            node=np.where(node['is_leaf'],node,tree[nxt])
        z[:,j%3]+=node['value']
    return .6*softmax(logits,axis=1)+.4*softmax(z,axis=1)

def select(x,w):
    p,A,B=features(x)
    e=B-A@w['eReg']
    u=np.clip(e/w['eScale'],-3,3)
    same=agree(x)
    ref=np.eye(3)[x['56H']]
    adj=np.c_[u,u*same[:,None],u[:,:3]*focus(x)[:,None]]@w['adjust']
    q=softmax(np.log(p.clip(1e-6))+adj/p.clip(.18),axis=1)
    base=1-(p*ref).sum(1)
    risk=base+np.c_[A,ref,base,same,(u[:,:3]*ref).sum(1),u[:,3:]]@w['risk']
    alt=(q-2*ref).argmax(1)
    diff=q[np.arange(len(q)),alt]-(q*ref).sum(1)
    signal=e[np.arange(len(q)),alt]
    change=same&(risk>.63)&(diff>-.045)&(signal>.035)
    change&=(alt!=x.fav.values)|((diff>.052)&(signal>.065))
    pb=B[:,1]
    gap=abs(B[:,0]-B[:,2])
    target=np.c_[pb,gap,abs(x.g48),pb*np.log1p(x.g47),pb*gap]
    control=np.c_[A,abs(p[:,0]-p[:,2]),abs(A[:,4]-A[:,6])]
    Z=np.clip((target-control@w['jReg'])/w['jScale'],-3,3)
    gain=p[:,1]-(p*ref).sum(1)+np.c_[Z,Z*focus(x)[:,None]]@w['jGain']
    draw=same&(x['56H'].values!=1)&(gain>-.075)&(Z[:,0]>1)&(pb>.29)
    # q is the last three-way distribution. E and J make discrete choices only.
    x[PROB]=q
    x['备选平']=same&(x['56H'].values!=1)
    x['增益过线']=x['备选平']&(gain>-.075)
    x['残差过线']=x['增益过线']&(Z[:,0]>1)
    x['盲平过线']=x['备选平']&(pb>.29)
    x['专项平']=draw
    return np.where(draw,1,np.where(change,alt,x['56H']))

def infer(rows,extra=()):
    w=weights()
    x=pd.DataFrame([{**{k:r[k] for k in cols},'day':r['batch']} for r in rows])
    if not x.sid.is_unique or not x.lg.isin(LEAGUES).all():
        raise ValueError('57L 比赛身份或白名单异常')
    arr=[np.stack(a) for a in zip(*(inputs(dict(r,day=r['batch'])) for r in rows))]
    if not (arr[0][:,[C.index(k) for k in ('281','82','104','177','115')],0]>1).all():
        raise ValueError('57L 需要固定五家公司有效初赔')
    _,_,_,x['fav'],low=markets(*arr)
    x['low']=low.round(6)
    x['age']=arr[2][:,0]
    h,e=buildseq(x,extra)
    net=neural(h,e,w)
    q,v,y=evidence55(x,arr,net)
    a=np.clip((v-w['mean55'])/w['std55'],-3,3)
    log=np.log(q)+a@w['W']+w['bias']
    x['55C']=roles(x,log+a@w['delta']-[w['price'],0,0]).argmax(1)
    x[['比分胜','比分平','比分负']]=roles(x,y)
    x[['融合胜','融合平','融合负']]=roles(x,softmax(log,axis=1))
    p,A=make56(x)
    z=np.c_[np.ones(len(x)),np.clip((A-w['robmean'])/w['robstd'],-3,3)]
    robust=softmax(np.log(p.clip(1e-6))+z@w['robB'],axis=1)
    alt=roles(x,np.log(robust)-[w['robl'],0,0]).argmax(1)
    if not np.isin(w['hplan'],[0,3]).all() or str(w['iplan'])!='55C':
        raise ValueError('57L 参数与推理代码不一致')
    x['56H']=np.where(w['hplan'][bands(x)]==3,alt,x['55C'])
    x['56I']=x['55C']
    g=graph(x,extra).set_index('sid').loc[x.sid].reset_index()
    x[P]=blind(g,w)
    x[['g47','g48','g53']]=g[['g47','g48','g53']]
    x['57L']=select(x,w)
    import balanced
    balanced.apply(x,arr,net[:,6:])
    return x

LABELS=('主胜','平局','客胜')
PROB=['57L主胜概率','57L平局概率','57L客胜概率']

def percent57(q):
    a=np.asarray(q,dtype=float)
    if a.shape!=(3,) or not np.isfinite(a).all() or (a<0).any() or abs(a.sum()-1)>1e-7:
        raise ValueError('57L 概率无效')
    raw=a*1000
    parts=np.floor(raw).astype(int)
    parts[np.argsort(parts-raw,kind="stable")[:1000-parts.sum()]]+=1
    return [f'{i/10:.1f}%' for i in parts]


def noon_inputs(rows, cache):
    """Reuse a verified pre-noon snapshot when later quotes have replaced it."""
    saved={}
    output=[]
    for r in rows:
        day=r["batch"]
        if day not in saved:
            path=cache/"noon"/(day+".json")
            snapshot=json.loads(path.read_text()) if path.is_file() else {}
            saved[day]={q["sid"]:q for q in snapshot.get("rows",[])}
        q=saved[day].get(r["sid"])
        same=q and all(q.get(key)==r[key] for key in cols+["eu"])
        if (same and q.get("forecast_at") and q["forecast_at"]<r["at"]
                and q.get("eu_fetched","")<=r.get("eu_fetched","")):
            output.append(q)
        else:
            output.append(r)
    return output

def attach(rows,hist,cache):
    result=infer(noon_inputs(rows,cache),hist)
    from balanced import PROBS
    for r,sid,k,q,base in zip(rows,result.sid,result['均衡版'],result[PROBS].values,result['57L'],strict=True):
        if r['sid']!=sid or k not in (0,1,2):
            raise ValueError('57L 结果错位')
        r['tierInput']=[int(result.loc[result.sid==sid,'fav'].iloc[0]),*map(float,q)]
        r['final57']=LABELS[base]
        r['balanced']=LABELS[k]
        r['fusionBal']=percent57(q)
        r['peakBal']=LABELS[int(np.argmax(q))]

def labeled_probs(r):
    return '｜'.join(f'{label} {v}' for label,v in zip(LABELS,r['fusionBal'],strict=True))

def display(rows):
    print("均衡版 正式首选",len(rows),"场","、".join(f"{k} {sum(r['balanced']==k for r in rows)} 场" for k in LABELS))
    print('均衡版 融合概率按主胜 / 平局 / 客胜排列。◆ 表示首选与最高概率项不同。')
    if "tier" in rows[0]:
        import tiers
        print(tiers.summary(r['tier'] for r in rows))
        if 'divergence45' in rows[0]:
            import divergence45 as d
            special=d.report_stats([dict(r['divergence45'],分级建议=r['tier'][1],筛选说明=r['tier'][2]) for r in rows])
            if special:print(d.report_line(special))
        if 'swap45' in rows[0]:
            import swap45 as sw
            stats=sw.report_stats([dict(zip(sw.COLUMNS,sw.columns(r)),分级建议=r['tier'][1]) for r in rows])
            if stats:print(sw.report_line(stats))
        for r in tiers.ordered(rows):
            print(r['at'],r['league'],r['home'],'vs',r['away'],'｜',labeled_probs(r),'→',tiers.advice(r['tier']),'｜首选',r['balanced'],'◆' if r['peakBal']!=r['balanced'] else '')
        print("以下为旧三模型对照，统计与分级无关。")
        return
    for r in sorted(rows,key=lambda r:r['at']):
        print(r['at'],r['league'],r['home'],'vs',r['away'],'｜',labeled_probs(r),'→ 推荐',r['balanced'],'◆' if r['peakBal']!=r['balanced'] else '')
    print("以下为旧三模型与风险对照，下方三模型的概率与次选不属于 均衡版。")

def html_summary(rows):
    from html import escape
    counts="、".join(f"{k} {sum(r['balanced']==k for r in rows)} 场" for k in LABELS)
    if 'tier' in rows[0]:
        import tiers
        body=[]
        for r in tiers.ordered(rows):
            mark=' ◆' if r['peakBal']!=r['balanced'] else ''
            body.append(f"<tr><td>{escape(r['at'][5:])}</td><td>{escape(r['league'])}</td><td>{escape(r['home'])} vs {escape(r['away'])}</td><td>{labeled_probs(r)}</td><td><b>{tiers.advice(r['tier'])}</b></td><td>{r['balanced']}{mark}</td></tr>")
        return (f'<h2>均衡版 正式首选 · {len(rows)} 场</h2><p>{counts}。{tiers.summary(r["tier"] for r in rows)}</p>'
                '<p>◆ 表示首选与最高概率项不同。风险提示保留首选供复盘，双选单独统计。</p>'
                '<div style="overflow:auto"><table style="width:100%;color:inherit;text-align:left"><thead><tr>'
                '<th>北京时间</th><th>赛事</th><th>对阵</th><th>融合概率</th><th>分级建议</th><th>全量首选</th>'
                '</tr></thead><tbody>'+''.join(body)+'</tbody></table></div><p>以下为三模型对照，不改变上表分级。</p>')
    body=''.join(f"<tr><td>{escape(r['at'][5:])}</td><td>{escape(r['league'])}</td><td>{escape(r['home'])} vs {escape(r['away'])}</td><td>{labeled_probs(r)}</td><td><b>推荐 {escape(r['balanced'])}{' ◆' if r['peakBal']!=r['balanced'] else ''}</b></td></tr>" for r in sorted(rows,key=lambda r:r['at']))
    return (f'<h2>均衡版 正式首选 · {len(rows)} 场</h2><p>{counts}。◆ 表示复核后首选与融合概率最高项不同。</p>'
            '<div style="max-height:54vh;overflow:auto"><table style="width:100%;color:inherit;text-align:left">'
            '<thead><tr><th>北京时间</th><th>赛事</th><th>主队 vs 客队</th><th>融合概率</th><th>均衡版</th></tr></thead>'
            f'<tbody>{body}</tbody></table></div><h2>三模型对照</h2>'
            '<p>以下筛选、概率、双选和一致性均为原三模型对照，不改变上表的 均衡版 正式首选。</p>')
