"""只按赛前能核对到的时点装配。过往比赛取至少32小时前的记录。"""
from base6 import *
from scipy.special import expit
from cash6 import clock_at
from collections import deque
from model import hour
from functools import lru_cache
GROUPS=['市场差异','技战术','阵容','伤停','成交']
def with_ids(archive):
    index={r['sid']:r for r in archive}
    valid=[]
    for r in read(HISTORY):
        if r['sid'] not in index:continue
        a=index[r['sid']]
        assert r['at']==a['at']
        if 'lg' in a:assert all(a[key]==r[key] for key in ('lg','home','away'))
        valid.append(({k:r[k] for k in ['at','sid','lg','home','away']},a.get('data',a)))
    assert len(valid)==len(index)
    return valid
def datasets(temporary=False):
    def source(key,file,need):
        if not temporary or (L/file).exists():return list(read(L/file))
        return [v for p in (U/key).glob('*.gz') for v in read(p) if need(v)]
    old=list(read(D/'技术全期.gz'))
    t=source('tech','补充技术.gz',lambda x:'issue' not in x['data'] and 'reason' not in x['data'])
    squad=source('line','先前首发伤停.gz',lambda x:'home' in x['data'])
    fpl={r['batch']:r for r in read(L/'午前英超出勤.gz')}
    cash={r['sid']:r for r in source('trades','午前市场成交.gz',lambda x:'fills' in x)}
    return with_ids(old+t),with_ids(squad),fpl,cash
def lagged(rows,history,extractor,summary,window):
    pools=defaultdict(lambda:deque(maxlen=12));j=0
    info=[]
    times=[]
    for r in rows:
        t=hour(r['at'])
        cutoff=t-32.
        while j<len(history) and hour(history[j][0]['at'])<=cutoff:
            match,a=history[j]
            tm=hour(match['at'])
            for role,k in enumerate(('home','away')):
                s=extractor(a,role)
                if s is not None:pools[match['lg'],match[k]].append((tm,s,match['sid']))
            j+=1
        both=[]
        for who in ('home','away'):
            prev=[v for v in pools[r['lg'],r[who]] if v[0]>=t-window*24]
            assert all(tm<=cutoff and q!=r['sid'] for tm,s,q in prev)
            times.append(prev[-1][0] if prev else 0.)
            both.append(summary(prev,t))
        info.append(both)
    return np.asarray(info,dtype=float),np.asarray(times).reshape(-1,2)
def tech(a,role):
    if not all(x in a for x in ('4','5')):return
    other=1-role
    if any(a['5'][i]>a['4'][i] or a['4'][i]>60 for i in range(2)):return
    return [a[k][j] if k in a else np.nan for k in ('4','5','47','7') for j in (role,other)]
def recent_tech(history,t):
    seq=history[-10:]
    if len(seq)<2:return [0.]*13
    a=np.array([v[1] for v in seq])
    w=np.exp(-np.array([t-v[0] for v in seq])/(24.*55))
    have=np.isfinite(a[:,4])
    v=np.isfinite(a[:,6])
    def avg(x,m):return np.average(x[m],weights=w[m],axis=0)
    shot,against,on,opp=np.average(a[:,:4],weights=w,axis=0)
    xg=xga=quality=diff=0.
    if have.sum()>=2:
        xg,xga=avg(a[:,4:6],have)
        quality=xg/max(2,avg(a[:,0],have))
        diff=avg(a[:,4]-a[:,5],have)
    press=avg(a[:,6]-a[:,7],v) if v.sum()>=2 else 0.
    return [len(seq),shot,against,on,opp,int(have.sum()),xg,xga,quality,diff,press,on/max(3,shot),on-opp]
def squad(a,role):
    b=a['home' if not role else 'away']
    return b if len(b['xi'])==11 else None
def losses(b):
    used=set(b['xi']+b['bench']);hurt={};sus=0
    for player,why in b['inj']:
        if not why or player in used or '复出' in why or any(q in why for q in ('转会','离队','国家队','归队','资格限制','未注册')):continue
        if '禁赛' in why or '停赛' in why or '红牌' in why or '黄牌' in why:sus+=1;continue
        if not re.search('伤|痛|术|炎|裂|病|骨|肌|背|疾|踝|韧带|恢复|膝|腿|肩|拉|挫|感染|脚|髋|腰|小毛|肋|腱|撞|劳损|身体',why):continue
        hurt[player]=.5 if ('疑' in why or '恢复' in why) else 1.
    return hurt,sus
def recent_squad(history,t):
    # 绝不利用目标场的首发。上轮伤情只标为历史，不能直接推断本轮缺席。
    seq=history[-6:]
    if len(seq)<2 or t-seq[-1][0]>45*24:return [0.]*13
    s=[v[1] for v in seq]
    starters=[set(x['xi']) for x in s]
    n=len(s)
    seen=Counter(x for team in starters[:-1] for x in team)
    main={x for x,k in seen.items() if k*2>=n-1}
    rotation=[11-len(a&b) for a,b in zip(starters,starters[1:])]
    form=sum(b['formation']!=a['formation'] for a,b in zip(s,s[1:]) if a['formation'] and b['formation'])
    dist=(t-seq[-1][0])/24
    hurt,sus=losses(s[-1]);back,_=losses(s[-2])
    prev=set(hurt)&set(back)
    decline=math.exp(-max(0,dist-6.)/12.)
    return [n,rotation[-1],sum(rotation)/len(rotation),len(main-starters[-1]),len(starters[-1]&set(s[-2]['bench'])),
       form/(n-1),len(set.union(*starters)),min(len(s[-1]['bench']),12),sum(hurt.values())*decline,
       sum(v for x,v in hurt.items() if x in main)*decline,len(prev)*decline,sus*decline,dist]
def snapshots(r,fpl):
    if r['lg']!='36' or r['batch'] not in fpl:return np.zeros((2,8))
    f=fpl[r['batch']]
    t=datetime.fromisoformat(f['stamp'])
    lag=(clock_at(r['batch']+' 12:00')-t.timestamp())/3600.
    assert 1<=lag<=40
    if not all(r[x] in f['teams'] for x in ('home','away')):return np.zeros((2,8))
    out=[]
    for k in ('home','away'):
        i,s,d,risk,att,back,pool,val,tot=f['teams'][r[k]]
        out.append([1,i,s,d,risk/max(3.,pool),att/max(3.,pool),back/max(3.,pool),val/max(2.,tot)])
    return out
def orderflow(r,lookup):
    z=lookup.get(r['sid'])
    if z is None:return np.zeros(20)
    end=z['end']
    assert end<=clock_at(r['batch']+' 12:00')<=clock_at(r['at']) and z['start']==end-48*3600
    arr=np.asarray(z['fills'],float)
    if not len(arr):return np.r_[1.,np.zeros(19)]
    tm,k,direction,amount=arr.T
    assert ((tm>=z['start'])&(tm<end)).all() and (amount>=49.99).all()
    assert np.isin(k,[0,1,2]).all() and np.isin(direction,[-1,1]).all()
    # 三类交易按结果统计。大单影响以平方根收缩，保留未收缩的成交金额和方向供核对。
    def agg(mask):
        a=np.sqrt(amount[mask].clip(0,10000))
        s=np.bincount(k[mask].astype(int),a*direction[mask],minlength=3)
        return s/(80.+a.sum())
    early=tm<end-24*3600
    allflow=agg(tm<end)
    late=agg(~early)
    side=np.bincount(k.astype(int),amount*direction,minlength=3)
    volume=np.bincount(k.astype(int),amount,minlength=3)
    return np.r_[1.,len(tm),amount.sum(),int(early.sum()),int((~early).sum()),allflow,late,late-agg(early),side,volume]
def matched(rows):
    def prob(v):
        p=1./np.array(v[:3]);return p/p.sum()
    x=[]
    for r in rows:
        snap=r.get('snapshot',{})
        if len(snap)<3:
            x.append(np.zeros(12));continue
        diff=np.array([prob(v)-prob(r['eu'][k]) for k,v in snap.items()])
        x.append(np.r_[np.median(diff,0),np.mean(np.sign(diff),0),diff.std(0),np.mean(abs(diff)>.03,0)])
    return np.asarray(x)
def attach(rows,sources):
    techs,players,fpl,trades=sources
    attack,at=lagged(rows,techs,tech,recent_tech,195)
    xi,xt=lagged(rows,players,squad,recent_squad,160)
    return dict(att=attack,techtime=at,xi=xi,xitime=xt,fpl=np.array([snapshots(r,fpl) for r in rows]),
                cash=np.array([orderflow(r,trades) for r in rows]),changes=matched(rows))
def coverage(d):
    return dict(射正=(d['att'][:,:,0]>=2).all(1),预期进球=(d['att'][:,:,5]>=2).all(1),
          过往首发=(d['xi'][:,:,0]>=2).all(1),既往伤停=(d['xi'][:,:,0]>=2).all(1)&(d['xi'][:,:,8:12].sum((1,2))>0),英超出勤=(d['fpl'][:,:,0]>0).all(1),
          对齐市场=d['cash'][:,0]>0,午前成交=d['cash'][:,1]>0,至少三笔=d['cash'][:,1]>=3,
          两段均有成交=(d['cash'][:,1]>=3)&(d['cash'][:,3]>0)&(d['cash'][:,4]>0))
def build(warm=False):
    rows=list(read(L/'统一赛前.gz')); d=attach(rows,datasets(warm))
    assert all(np.isfinite(a).all() for a in d.values())
    d['sid']=np.array([r['sid'] for r in rows])
    for k,v in coverage(d).items():print(k,int(v.sum()),flush=True)
    np.savez_compressed((U/'temp.npz' if warm else L/'附加信号.npz'),**d)
def load6(warm=False):
    with np.load(L/'基础概率.npz') as a,np.load((U/'temp.npz' if warm else L/'附加信号.npz')) as b:
        assert np.array_equal(a['sid'],b['sid'])
        return dict(a)|dict(b)
if __name__=='__main__':build('--warm' in sys.argv)
