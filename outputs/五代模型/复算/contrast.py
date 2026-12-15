"""同场控制平局判断，研究在主客接近时，独立竞技证据是否有用。"""
from develop import *

def distinct(d,p,weight):
    odds=axes(p)
    residual=(d['skill'][:,1]-odds[:,1]).clip(-1.2,1.2)
    # 盘口差距大时证据不足以改选。接近时把独立强弱和过往超出让球预期表现纳入。
    opposition=.75*residual+.25*d['dev'][:,1].clip(-.20,.20)*d['has']/.20
    reliable=.58+.42*(d['depth'].clip(0,6)/6)
    signal=np.clip(1-abs(odds[:,1])/.85,0.,1.)*reliable*opposition
    odds[:,1]+=weight*signal
    return recouple(odds)

def roll(d,y):
    seqs=[]
    for left,right in [('2025-08-01','2026-01-01'),('2026-01-01','2026-05-01'),('2026-05-01','2026-10-01')]:
        tr=d['at']<prior(left)
        va=(d['at']>=left)&(d['at']<right)
        p=probabilities(cut(d,va),train(cut(d,tr),y[tr]))['稳健融合']
        seqs.append((va,p))
    allval=np.any([i for i,z in seqs],0)
    return cut(d,allval),y[allval],np.vstack([z for i,z in seqs]),[i[allval] for i,z in seqs]
def compare(d,y):
    data,y,p,periods=roll(d,y)
    base=metrics(y,data['fav'],data['base'],data['baseprob'])
    out=[]
    for k in (0.,.12,.20,.28,.36):
        pp=distinct(data,p,k)
        for floor,gap in [(.285,.075),(.295,.095),(.30,.095),(.30,.115),(.305,.075),(.305,.095),(.305,.115)]:
            f=decide(pp,floor,gap)
            s=metrics(y,data['fav'],f,pp)
            ds=[int(np.sum(f[m]==y[m])-np.sum(data['base'][m]==y[m])) for m in periods]
            out.append(dict(weight=k,floor=floor,gap=gap,delta=s['hit']-base['hit'],**s,periods=ds))
    return base,out
if __name__=='__main__':
    d=load('开发')
    base,out=compare(d,d.pop('target'))
    for x in out:
        print(x['weight'],x['floor'],x['gap'],x['delta'],x['picked'],x['drawhit'],round(100*x['prec'],2),round(100*x['agree'],2),round(x['logloss'],5),x['periods'])
