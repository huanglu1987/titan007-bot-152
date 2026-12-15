"""从只读历史档案组装赛前输入，标签另存，不改旧版文件。"""
from env15 import *
from inputs13 import clean

b=np.load(V/'matches.npz');s=np.load(V/'settle.npz')
a=np.load(V/'anchor.npy')
R=V.parent/'v14'
for name,h in rd(R/'来源.json')['files'].items():assert digest(R/name)==h
t=np.load(R/'临场.npz');t0=np.load(R/'午间.npz');pt=np.load(R/'独立赛果.npz');sy=np.load(R/'结算.npz')
ma=b['cohort']=='main'
assert np.array_equal(b['sid'],s['sid'])
for vf in [t,t0,pt,sy]: assert np.array_equal(vf['sid'],b['sid'][ma])
assert np.array_equal(b['book'][ma],t['opening']) and np.array_equal(t['opening'],t0['opening'])
assert np.array_equal(s['y'][ma],sy['y']) and np.allclose(a[ma],pt['prob'],rtol=0,atol=1e-12)

sid,at,day,cohort,book,info=[b[f] for f in ['sid','at','day','cohort','book','info']]
p=a
y=s['y']
new=np.load(V/'new_locked.npz');newid=new['sid']
xx=list(textrows(D/'新增独立组午间核对.csv'))
assert len(xx)==3300 and np.array_equal(newid,[int(r['比赛ID']) for r in xx])
srcs=['四代模型/数据/独立赛前.gz','四代模型/数据/全域赛前.gz','五代模型/数据/追加赛前.gz','六代模型/数据/末两日赛前.gz','八代模型/数据/无比分字段.gz','球探胜平负/data/markets.jsonl.gz','六代模型/数据/统一赛前.gz','十代收益与回撤/数据/扩展报价.gz']
z=np.load(W/'scores.npz')
idx={int(k):i for i,k in enumerate(z['sid'])}
ix=[idx[k] for k in newid]
times=z['at'][ix]
need=dict(zip(newid,times)); ex={};count=Counter()
for src in srcs:
    for r in gz(O/src):
        k=r['sid']
        if k not in need or r['at']!=need[k] or (r.get('listed_time') and r['at']!=r['listed_time']):continue
        if r['at']<=batch(r['at'])+' 12:00':continue
        mat=clean(r)
        if mat is None:continue
        ex[k]=(mat,[r['league'],r['home'],r['away'],r['lg']])
        del need[k];count[src]+=1
    if not need:break
assert not need
m2=np.stack([ex[k][0] for k in newid]); ii=np.array([ex[k][1] for k in newid])
assert np.array_equal(times,[r["开球时间"] for r in xx])
assert np.array_equal((m2[:,:,0]>1).sum(1),[int(r['公司数']) for r in xx])
assert np.array_equal(np.array(LABELS)[z['y'][ix]],[r["赛果"] for r in xx])
assert np.array_equal(new['v12'],bot12.first(z['p'][ix]))
sid=np.r_[sid,newid];at=np.r_[at,times];day=np.r_[day,[batch(t) for t in times]]
cohort=np.r_[cohort,['new']*len(newid)]
book=np.concatenate([book,m2]);info=np.vstack([info,ii])
p=np.vstack([p,z["p"][ix]]);y=np.r_[y,z['y'][ix]]

assert len(set(sid))==len(sid)==len(set(zip(at,info[:,1],info[:,2])))
before=cohort=='early'
ix2=[idx[k] for k in sid[~before]]
for key,arr in [('at',at),('y',y),('p',p),('first',bot12.first(p))]:
    np.testing.assert_array_equal(z[key][ix2],arr[~before])
e=np.load(V/'early.npz')
ord0={key:i for i,key in enumerate(e['sid'])}
np.testing.assert_array_equal(p[before],e['p'][[ord0[k] for k in sid[before]]])
assert ((book[:,:,0]>1).sum(1)>=5).all()
assert np.array_equal(day,[batch(v) for v in at])
assert np.isin(y,[0,1,2]).all() and (p>0).all() and np.allclose(p.sum(1),1.)
# 核对全部检验场的战绩概率，确认可从正式锁定权重重现。
hist=np.load(W/'matrix.npz')
lookup={v:i for i,v in enumerate(hist['sid'])}
mask=at>=HOLD
x=hist['x'][[lookup[k] for k in sid[mask]],:59]
np.testing.assert_allclose(bot12.from_matrix(x)[0],p[mask],atol=1e-10,rtol=0)
C.mkdir(exist_ok=True)
np.savez_compressed(C/'赛前.npz',sid=sid,at=at,day=day,cohort=cohort,opening=book,info=info,p=p)
np.savez(C/'赛果.npz',sid=sid,y=y)
save(C/'来源.json',dict(n=len(sid),original={str(k):int(v) for k,v in Counter(cohort).items()},extra=dict(count),
    inputs=digest(C/'赛前.npz'),outcomes=digest(C/'赛果.npz'),sources14=rd(R/'来源.json')['files']))
print(rd(C/'来源.json'))
