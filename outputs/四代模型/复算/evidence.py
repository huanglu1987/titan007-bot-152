"""整合交叉期外推赛前信号。技术表现和角球只取先前的完场数据。"""
from collections import defaultdict,deque
from datetime import datetime,timedelta
import numpy as np
from collect import W,D,ROOT,HISTORY,read,ZONE
from markets import indexes
from signals import adequate,can_blend,label_market
from model import implied,LABELS,line_features
from draw_model import combine
from football import norm

def tech_history(rows,archive,history=None):
    pool={r['sid']:r for r in archive}
    needed={r['lg'] for r in rows}
    if history is None:history=read(HISTORY)
    games=[]
    for r in history:
        t=pool.get(r['sid'])
        if not t or r['at']!=t['at'] or r['lg'] not in needed:continue
        games.append((r['at'],r,t))
    games.sort(key=lambda x:x[0])
    n=len(rows)
    # 键值为联赛、球队、统计类别。保留最近 10 场，旧于 210 天自动过期。
    states=defaultdict(lambda:deque(maxlen=10))
    stats=np.zeros((n,10))
    j=0
    for i in sorted(range(n),key=lambda i:rows[i]['at']):
        r=rows[i]
        at=datetime.fromisoformat(r['at'])
        limit=(at-timedelta(hours=32)).strftime('%Y-%m-%d %H:%M')
        lower=(at-timedelta(days=210)).strftime('%Y-%m-%d %H:%M')
        while j<len(games) and games[j][0]<=limit:
            stamp,g,t=games[j]
            for cid in ('4','5','7','11','47'):
                if cid not in t:continue
                a,b=t[cid]
                for who,sgn in (('home',1),('away',-1)):
                    states[g['lg'],g[who],cid].append((stamp,(a-b)*sgn,a+b))
            j+=1
        for k,cid in enumerate(('4','5','7','11','47')):
            values=[]
            for who in ('home','away'):
                a=[(x,y) for tm,x,y in states[r['lg'],r[who],cid] if tm>=lower]
                if len(a)<2:break
                values.append(np.mean(a,axis=0))
            if len(values)==2:
                stats[i,2*k]=values[0][0]-values[1][0]
                stats[i,2*k+1]=(values[0][1]+values[1][1])/2
    return stats

def prior_corners(r):
    data=r.get('past') or []
    sides=[]
    if len(data)!=2:return [0.,0.,0.,0.]
    t=datetime.fromisoformat(r['at']).replace(tzinfo=ZONE).timestamp()-32*3600
    for xs in data:
        valid=[]
        for a in xs:
            stamp,sid,loc,gh,ga,h1,a1,ch,ca,_,_=a
            if stamp>t or sid==r['sid']:raise ValueError('近期技术数据越过截点')
            if min(ch,ca)<0 or max(ch,ca)>25 or ch+ca==0:continue
            valid.append(((ch-ca)*(1-2*loc),ch+ca,int(gh==ga),int(gh+ga<3)))
        if len(valid)<3:return [0.,0.,0.,0.]
        sides.append(np.mean(valid,axis=0))
    return [sides[0][0]-sides[1][0],*((sides[0]+sides[1])[1:]/2)]
def independent(rows):
    with np.load(D/'分期赛前信号.npz') as f:
        idx=indexes(f['sid'],np.array([r['sid'] for r in rows]))
        return {k:f[k][idx] for k in f.files if k not in ('sid','old')}
def inputs(rows,ind,tech):
    n=len(rows)
    b=np.array([r['probs'] for r in rows])
    oldform=np.array([r['form_probs'] for r in rows])
    first=np.array([LABELS.index(r['pick']) for r in rows])
    second=np.array([LABELS.index(r['second']) if r['second'] else -1 for r in rows])
    asian=np.array([r['asia'] for r in rows])
    form=.58*ind['strength']+.24*ind['dc']+.18*ind['bi']
    form=combine(form,.72*form[:,1]+.28*(1-ind['draws'][:,0]))
    # 竞技实力不知道赔率，pastline 只使用双方更早比赛的赛历盘口。
    latent=.55*form+.45*ind['pastline']
    fav=np.full(n,-1)
    move=np.zeros((n,3))
    low=np.zeros((n,2))
    line=np.zeros((n,3))
    eu=b.copy()
    c=np.zeros((n,6))
    for i,r in enumerate(rows):
        ee=r['eu']; ah=r['ah']
        line[i]=line_features(r)[:3]
        c[i,:3]=[len(ee),len(ah),int(can_blend(r) and adequate(r))]
        if ee:
            eu[i],sd,_=implied(ee)
            prices=np.asarray([v[:3] for v in ee.values()]).mean(0)
            z=np.sort(prices)
            fav[i]=label_market(r)
            low[i]=[z[0],z[1]-z[0]]
            c[i,3]=sd.sum()
            snap=r.get('snapshot',{})
            if len(snap)>=3:
                prior=implied({k:ee[k] for k in snap})[0]
                move[i]=np.clip(implied(snap)[0]-prior,-.18,.18)
                c[i,4]=len(snap)
        c[i,5]=r['samples']
    corners=np.array([prior_corners(r) for r in rows])
    return dict(base=b,first=first,second=second,eu=eu,form=form,oldform=oldform,latent=latent,asian=asian,
        move=move,prices=low,line=line,c=c,corners=corners,tech=tech,fav=fav,**ind)
def load(group,techpath=None):
    rows=list(read(D/(group+'参照.gz')))
    ts=tech_history(rows,read(techpath)) if techpath else np.zeros((len(rows),10))
    return rows,inputs(rows,independent(rows),ts)
def split(d,idx):
    return {k:v[idx] for k,v in d.items()}
def features(d,drift=True,use_stats=True):
    b,lat,ah=d['base'],d['latent'],d['asian']
    c=d['c']; hasEu=(c[:,0]>0); hasAH=(c[:,1]>0)
    sparse=(c[:,2]==0)
    no=~(hasEu|hasAH)
    close=np.clip(1-(np.sort(b)[:,2]-np.sort(b)[:,1])/.24,0,1)
    # 纯实力在缺盘或两项接近时占比较高，亚盘独立预测单独参与。
    wf=np.select([no,~hasEu,~hasAH,sparse],[.88,.29,.22,.15],.065)+.055*close
    wa=hasAH*hasEu*(.105+.055*close)
    prior=b+(lat-b)*wf[:,None]+(ah-b)*wa[:,None]
    prior=norm(prior)
    if drift:
        delta=d['move']
        ratio=np.log(np.maximum(.02,d['eu']+delta)/np.maximum(.02,d['eu']))
        prior=norm(prior*np.exp(.70*np.clip(ratio,-1.,1.)))
    else:delta=np.zeros_like(b)
    prices,gaps=d['prices'].T
    corner,tech=(d['corners'],d['tech']) if use_stats else (np.zeros_like(d['corners']),np.zeros_like(d['tech']))
    # 技术数据缺失时，差异为中性并单独提供可用标志。绝不把没有数据当成 0 次射门。
    def center(x,center):
        return np.where(x>0,x-center,0.)
    support=np.column_stack([tech[:,0],tech[:,2],tech[:,4],tech[:,6],tech[:,8],center(tech[:,1],25),
                             center(tech[:,3],8),center(tech[:,9],2.8),tech[:,1]>0,tech[:,9]>0,
                             corner[:,0],center(corner[:,1],9),np.where(corner[:,1]>0,corner[:,2]-.25,0.),
                             np.where(corner[:,1]>0,corner[:,3]-.5,0.)])
    mu=d['mu']
    x=np.column_stack([np.log(b[:,0]/b[:,2]),b[:,1],close,no,hasEu,hasAH,sparse,c[:,3],c[:,5],
               (ah-b)[:,:2]*hasAH[:,None],(lat-b)[:,:2],(d['strength']-d['oldform'])[:,:2],
               (d['bi']-d['dc'])[:,:2],np.abs(mu[:,0]-mu[:,1]),mu.sum(1),d['low'][:,:1],
               1-d['draws'][:,0]-b[:,1],d['line'][:,2],delta[:,:2],support])
    fav=d['fav'].clip(0)
    ix=np.arange(len(b))
    lowbin=np.searchsorted([1.50,1.80,2.10,2.40],prices,side='right')
    gapbin=np.searchsorted([.15,.40,.80,1.50],gaps,side='right')
    favx=np.column_stack([b[ix,fav],fav==0,fav==1,lowbin,gapbin,np.minimum(prices,3.5),np.minimum(gaps,2),
              (ah-b)[ix,fav]*hasAH,(lat-b)[ix,fav],(d['form']-b)[ix,fav],delta[ix,fav],c[:,3],sparse,
              (2*(fav==0).astype(float)-1)[:,None]*support[:,[0,1,2,3,4,10]],(lat.argmax(1)!=fav),
              (ah.argmax(1)!=fav)*hasAH])
    # 单独学习平局战胜主客最优项的条件概率。绝不直接把二分类分数当三分类平局概率。
    dx=np.column_stack([close,prior[:,1],1-d['draws'][:,0],d['draws'][:,1:],d['low'],d['dc'][:,1],
              np.abs(ah[:,0]-ah[:,2]),np.abs(lat[:,0]-lat[:,2]),np.abs(mu[:,0]-mu[:,1]),mu.sum(1),
              d['line'][:,1:3],sparse,no,delta[:,1],np.abs(support[:,[0,1,4,10]]),support[:,[5,6,7,11,12,13]]])
    return prior,x,favx,dx
