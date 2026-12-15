"""不看当前赔率，分期预测两队进球、赛果和三类平局。历史盘口另建模型。"""
from collect import W,ROOT,D,digest
from history4 import prior,FOLDS
from profiles import HIST_MARKET
from scipy.optimize import minimize_scalar
from pathlib import Path
from time import monotonic
import numpy as np
import xgboost as xgb
import json,sys,gc

M=ROOT/'权重'
def norm(p):
    return p/p.sum(1,keepdims=True)
def score_probs(h,a,rho=0.,fraction=0.):
    # 共同进球成分不改变两队进球差。Dixon-Coles 和双变量泊松分开估计。
    assert not (rho and fraction)
    shared=np.minimum(h,a)*fraction
    x,y=h-shared,a-shared
    ph,pa=np.exp(-x),np.exp(-y)
    d=ph*pa
    both0=d*np.exp(-shared)
    both1=both0*(shared+x*y)
    home,away=ph*0,ph*0
    sh,sa=ph.copy(),pa.copy()
    for g in range(1,35):
        ph=ph*x/g
        pa=pa*y/g
        home+=ph*sa
        away+=pa*sh
        d+=ph*pa
        sh+=ph
        sa+=pa
    delta=-np.clip(rho,-.99/np.maximum(h,a),np.minimum(.99,.99/(h*a)))*h*a*np.exp(-h-a)
    p=norm(np.column_stack((home-delta,d+2*delta,away-delta)))
    return p,np.column_stack((both0+delta,both1+delta))
def dependence(mu,goals):
    h,a=mu.T
    g,b=goals.T
    assert (goals>=0).all()
    c=np.select([(g==0)&(b==0),(g==0)&(b==1),(g==1)&(b==0),(g==1)&(b==1)],[-h*a,h,a,-1.],0)
    sel=(c!=0)
    rho=minimize_scalar(lambda r:-np.log(1+c[sel]*np.clip(r,-.99/np.maximum(h[sel],a[sel]),np.minimum(.99,.99/(h[sel]*a[sel])))).mean(),
                        bounds=(-.25,.12),method='bounded').x
    # 将共同进球率设为较小进球期望的固定比例，以此前的比分似然估计。
    sel=(g<=12)&(b<=12)
    h,a,g,b=[z[sel].astype(float) for z in [h,a,g,b]]
    def loss(t):
        shared=np.minimum(h,a)*t
        x,y=h-shared,a-shared
        part=np.ones(len(x))
        total=part.copy()
        for j in range(1,13):
            part*=np.maximum(0,g-j+1)*np.maximum(0,b-j+1)*shared/(x*y*j)
            total+=part
        return np.mean(x+y+shared-g*np.log(x)-b*np.log(y)-np.log(total))
    frac=minimize_scalar(loss,bounds=(0,.45),method='bounded').x
    return [float(rho),float(frac)]
def learn(x,y,name,save):
    par=dict(tree_method='hist',nthread=3,max_depth=5,eta=.075,subsample=.86,colsample_bytree=.78,
             min_child_weight=135,max_bin=80,reg_lambda=18,seed=2460,verbosity=0)
    if name in ('主队进球','客队进球'):
        par.update(objective='count:poisson',base_score=float(y.mean()),max_delta_step=.45,min_child_weight=220)
        steps=135
    else:
        par.update(objective='multi:softprob',num_class=4 if name=='平局专项' else 3)
        steps=100 if name=='平局专项' else 135
    train=xgb.QuantileDMatrix(x,label=y,max_bin=par['max_bin'],nthread=3)
    m=xgb.train(par,train,num_boost_round=steps)
    if save:m.save_model(M/(name+'.ubj'))
    return m
def predict(m,x):
    return m.inplace_predict(np.ascontiguousarray(x)).astype(float)
def read_model(name):
    b=xgb.Booster(); b.load_model(M/(name+'.ubj')); b.set_param({'nthread':2})
    return b
def assemble(pred,params):
    h,a=pred['主队进球'].clip(.1,8),pred['客队进球'].clip(.1,8)
    dc,sdc=score_probs(h,a,rho=params[0])
    bi,sbi=score_probs(h,a,fraction=params[1])
    return dict(mu=np.c_[h,a],dc=dc,bi=bi,low=.5*(sdc+sbi),strength=norm(pred['竞技实力']),
                draws=norm(pred['平局专项']),pastline=norm(pred['历史让球']))
def future(h,c,pro):
    x=np.column_stack([h,c,pro]).astype('f4')
    p={}
    for name in ('主队进球','客队进球','平局专项','竞技实力','历史让球'):
        p[name]=predict(read_model(name),x if name=='历史让球' else x[:,:-len(HIST_MARKET)])
    return assemble(p,json.loads((M/'比分参数.json').read_text())[-1]['参数'])
def run():
    t=monotonic()
    with np.load(W/'index.npz') as f:
        at,g,sid=f['at'],f['goals'],f['sid']
    y=np.sign(g[:,1]-g[:,0])+1
    targets={'主队进球':np.minimum(g[:,0],10),'客队进球':np.minimum(g[:,1],10),'竞技实力':y,
             '平局专项':np.where(y!=1,0,np.minimum(g[:,0]+1,3)),'历史让球':y}
    xp=np.column_stack([np.load(W/(k+'.npy'),mmap_mode='r') for k in ('basic','context','profiles')])
    out,stats={},[]
    first=at.searchsorted('2022-11-01')
    begin=at.searchsorted(FOLDS[0])
    for stage,end in zip(FOLDS,FOLDS[1:]+['9999']):
        last,start,stop=at.searchsorted([prior(stage),stage,end])
        assert np.min(g[first:last])>=0 and at[last-1]<prior(stage)
        params=dependence(out['mu'][begin:last],g[begin:last]) if start>begin else [0.,0.]
        temp={}
        for name,z in targets.items():
            a=max(first,at.searchsorted('2023-09-01')) if name=='历史让球' else first
            x=xp if name=='历史让球' else xp[:,:-len(HIST_MARKET)]
            path=W/(stage+name+'.npy')
            if path.exists():
                temp[name]=np.load(path)
            else:
                b=learn(x[a:last],z[a:last],name,stage==FOLDS[-1])
                temp[name]=predict(b,x[start:stop])
                np.save(path,temp[name])
                del b
                gc.collect()
            print(stage,name,last-a,round(monotonic()-t,1),flush=True)
        parts=assemble(temp,params)
        for k,x in parts.items():
            if k not in out:out[k]=np.zeros((len(at),x.shape[1]))
            out[k][start:stop]=x
            assert np.isfinite(x).all()
        stats.append(dict(起点=stage,训练首场=str(at[first]),训练末场=str(at[last-1]),样本量=int(last-first),
                          历史让球样本=int(last-at.searchsorted('2023-09-01')),参数=params,预测场次=int(stop-start)))
        print(stats[-1],flush=True)
    (M/'比分参数.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2))
    np.savez(W/'independent.npz',sid=sid[begin:],**{k:x[begin:] for k,x in out.items()})
if __name__=='__main__':run()
