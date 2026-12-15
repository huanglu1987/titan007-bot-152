"""按时间回放。统计前序比赛半场、强度、节奏及历史让球，市场列与纯竞技列隔离。"""
import math
from collections import defaultdict,deque
from datetime import datetime
import numpy as np
from collect import W,D,read
from history4 import hour,input_rows

NAMES=['跨赛事等级差','跨赛事绝对差','跨赛事强弱波动','跨赛事间隔差','跨赛事负荷差','跨赛事有效量',
       '非友谊主队表现','非友谊客队表现','攻防净差','队内攻防幅度','强弱差绝对值','近期射入总和','近期失球总和',
       '上半场攻防差','半场总进球','半场相同率','零比零率','一比一率','相持小比分率','双方均有进球率',
       '近期样本衰减差','过往名次差','过往名次有效性','主场分差','主场分差绝对值','球队本赛事样本和',
       '联赛层级样本','年龄组','女足','友谊','杯赛','开球月份','间隔长短和','赛事内大比分率','近期波动合计']
HIST_MARKET=['历史让球预期差','历史盘口绝对差','相对历史让球表现差','历史大小盘均值','两队已见盘口量','两队盘口覆盖差','历史让球与实力差']
class Side:
    __slots__=('attack','defense','ft','at','ns','grade','recent','skill','venue','line','count','fast','rank')
    def __init__(self):
        self.attack=self.defense=self.grade=self.skill=self.fast=0.
        self.ft=None
        self.at=deque(maxlen=10)
        self.ns=self.count=0
        self.recent=deque(maxlen=14)
        self.line=[0.,0.,2.75]
        self.venue=[0.,0.]
        self.rank=None
    def decay(self,t):
        return math.exp(-max(0,t-(self.ft or t)-60*24)/6800.)
    def summary(self,t):
        n=len(self.recent)
        decay=self.decay(t)
        if not n:return (1.36,1.36,0.,1.20,.40,.08,.11,.35,.5,.05,1.45)
        alpha=decay/(n+4)
        return tuple(p+alpha*(sum(k)-p*n) for p,k in zip((1.36,1.36,0.,1.2,.40,.08,.11,.35,.50,.05,1.45),zip(*self.recent)))
    def update(self,t,gf,ga,role,vals,mu,expected,market,adj):
        hg,ag,rank,card=vals
        d=self.decay(t)
        if self.ft and t-self.ft>250*24:self.recent.clear()
        diff=min(5,max(-5,gf-ga))
        error=(max(-3,min(3,diff-expected)))
        self.skill=.99*d*self.skill+.078*error
        self.fast=.9*d*self.fast+.145*error
        self.venue[role]=d*.94*self.venue[role]+.125*error
        self.attack=.986*d*self.attack+.074*max(-2,min(3,gf-mu))
        self.defense=.986*d*self.defense+.074*max(-2,min(3,ga-adj))
        self.ns+=1
        if rank>0:self.rank=(t,min(rank,32))
        self.recent.append((min(6,gf),min(6,ga),hg-ag if min(hg,ag)>=0 else 0,
                            hg+ag if min(hg,ag)>=0 else 1.20,float(hg==ag) if min(hg,ag)>=0 else .40,
                            gf==ga==0,gf==ga==1,gf+ga<=2 and abs(gf-ga)<=1,gf*ga>0,0,abs(diff)))
        if market[0] is not None:
            line,goals,adjusted=market
            self.line[0]=d*.87*self.line[0]+.13*max(-4,min(4,adjusted))
            self.line[1]=d*.83*self.line[1]+.17*max(-3,min(3,diff-line))
            if goals and 0<goals<=8:self.line[2]=.84*self.line[2]+.16*goals
            self.count+=1
        self.ft=t

class State:
    def __init__(self,prev):
        self.teams=defaultdict(Side)
        self.all=defaultdict(Side)
        self.lg=defaultdict(lambda:[0,0,0,0])
        self.prev=prev
    def update(self,r,t):
        lg,H,A=r['lg'],r['home'],r['away']
        n,ha,gs,big=self.lg[lg]
        s=self.teams[lg,H]; v=self.teams[lg,A]
        h,a=self.all[H],self.all[A]
        g,b=r['hg'],r['ag']
        u,w=s.decay(t),v.decay(t)
        edge=min(.6,max(-.20,(ha+11)/(n+45)))*(1-r['neutral'])
        av=(gs+122)/(n+45)/2
        diff=s.skill*u-v.skill*w+edge
        att=av+(s.attack*u+v.defense*w)+.5*edge
        opp=av+(v.attack*w+s.defense*u)-.5*edge
        gf=h.grade*h.decay(t); ga=a.grade*a.decay(t)
        delta=.063*max(-3,min(3,g-b-(gf-ga+edge)))
        weight=.55 if '友谊' in r['league'] else 1.
        for side,score,change in ((h,gf,delta),(a,ga,-delta)):
            side.grade=.997*score+weight*change
            side.at.append(t); side.ft=t; side.ns+=1
        hx,ax,hr,ar,ch,ca,hand,total=self.prev.get(r['sid'],(-1,-1,0,0,0,0,None,None))
        bias=(hand-edge+v.line[0]*w if hand is not None else 0)
        inv=(-hand+edge+s.line[0]*u if hand is not None else 0)
        s.update(t,g,b,0,(hx,ax,hr,ch),att,diff,(hand,total,bias),opp)
        v.update(t,b,g,1,(ax,hx,ar,ca),opp,-diff,(-hand if hand is not None else None,total,inv),att)
        self.lg[lg]=[n+1,ha+max(-5,min(5,g-b)),gs+min(10,g+b),big+int(g+b>=4)]
    def features(self,r,t):
        lg,H,A=r['lg'],r['home'],r['away']
        name=r['league']
        n,ha,gs,big=self.lg[lg]
        s=self.teams[lg,H];v=self.teams[lg,A]
        h,a=self.all[H],self.all[A]
        u,w=s.decay(t),v.decay(t)
        f=h.grade*h.decay(t)-a.grade*a.decay(t)
        rest=lambda x:min(30,(t-(x.ft or t-168))/24.)
        load=lambda x:sum(k>t-14*24 for k in x.at)
        x,y=s.summary(t),v.summary(t)
        dk=s.skill*u-v.skill*w
        venue=s.venue[0]*u-v.venue[1]*w
        ranked=bool(s.rank and v.rank and t-max(s.rank[0],v.rank[0])<24*110 and t-min(s.rank[0],v.rank[0])<24*140)
        line=s.line[0]*u-v.line[0]*w
        return [f,abs(f),f-dk,rest(h)-rest(a),load(h)-load(a),min(h.ns,a.ns,50),s.skill*u,v.skill*w,dk,
                s.fast*u-v.fast*w,abs(dk),x[0]+y[0],x[1]+y[1],x[2]-y[2],x[3]+y[3],x[4]+y[4],x[5]+y[5],x[6]+y[6],
                x[7]+y[7],x[8]+y[8],x[9]-y[9],v.rank[1]-s.rank[1] if ranked else 0,ranked,venue,abs(venue),
                min(s.ns,100)+min(v.ns,100),math.log1p(n),('青' in name or 'U1' in name or 'U2' in name),
                '女' in name,'友谊' in name,'杯' in name,int(r['at'][5:7]),rest(h)+rest(a),(big+14)/(n+45),x[10]+y[10],
                line,abs(line),s.line[1]*u-v.line[1]*w,(s.line[2]+v.line[2])/2,min(s.count,v.count,50),
                min(s.count,50)-min(v.count,50),line-dk]

def replay(history,targets,prev,count):
    state=State(prev)
    it=iter(history)
    r=next(it,None)
    rt=hour(r['at']) if r is not None else math.inf
    out=np.empty((count,len(NAMES)+len(HIST_MARKET)),np.float32)
    last=-1
    for i,row in enumerate(targets):
        t=hour(row['at'])
        assert last<=t
        last=t
        while rt<=t-32:
            state.update(r,rt)
            r=next(it,None)
            rt=hour(r['at']) if r is not None else math.inf
        out[i]=state.features(row,t)
    assert i+1==count and np.isfinite(out).all()
    return out
if __name__=='__main__':
    past={r[0]:r[1:] for r in read(D/'过往半场与赛历.gz')}
    n=len(np.load(W/'index.npz')['sid'])
    print('前序比赛',len(past),flush=True)
    x=replay(input_rows(),input_rows(),past,n)
    np.save(W/'profiles.npy',x)
    print('完成',x.shape,flush=True)
