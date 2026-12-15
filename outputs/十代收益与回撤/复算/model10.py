"""第九轮去阵容保留成交为唯一预测起点。十代只在原方向上做筛选、校准和模拟风险约束。"""
from source10 import *
from scipy.optimize import minimize
from scipy.special import logsumexp
from math import sqrt
KEYS10={'base':'原去阵容方案','liquid':'仅要求有成交','floor':'成交达标且预期至少4%','trim':'预期4%至不足10% · 等额',
        'risk':'预期4%至不足10% · 控制风险','sizing':'只控制风险','cal':'逐月校准 · 等额','agree':'独立报价确认 · 等额'}
FROZEN='risk'
BUCKETS=['2026-%02d'%i for i in range(5,13)]+['live']
AMOUNT=3.
def no_line(d):
    w=load_weights()['no_line']
    # 只用不含阵容、出勤和人员状态的特征。与不同版本数据矩阵兼容。
    identity={'former','actual','health'}
    x={k:v for k,v in d.items() if k not in identity}
    x.update({k:np.zeros((len(d['sid']),2,12)) for k in identity})
    return x,w
def infer10(d):
    x,w=no_line(d)
    time9(x)
    p,market,peer=probs9(x,w)
    col=ORDER.index(KEY9);price=x['book'][:,col];i=np.arange(len(p))
    yes=(peer>=3)&(price.min(1)>1.)&x['eligible']
    expected=p*(1+(price-1)*(1-LOSS9))-1
    b=np.where((price>1.)&(price<=DECIMAL_MAX),expected,-np.inf).argmax(1)
    active=yes&(expected[i,b]>=THRESHOLD)&(price[i,b]<=DECIMAL_MAX)
    return dict(prob=p,market=market,first=first9(x,p),peer=peer,available=yes,
        sel=np.where(active,b,-1),price=np.where(active,price[i,b],0.),ev=np.where(active,expected[i,b],0.),
        quote=np.where(active,x['qtime'][:,col],''),delay=np.where(active,x['delay'][i,col,b],0.))
def features10(d,s):
    # 成交、公司间分歧和初赔变化，使用固定尺度。校准器不使用本公司当前报价。
    x,w=no_line(d)
    fair,op,n,sd,sharp,_=fair9(x,KEY9)
    money=x['fund'];enable=(money[:,1]>=3)[:,None];has_both=enable&(money[:,3:4]>0)&(money[:,4:5]>0)
    delta=np.log(s['prob']/fair)
    direct=money[:,5:8]*enable;recent=money[:,8:11]*enable
    strength=np.minimum(np.log1p(money[:,1:2])/4,2)*enable
    flags=np.tile(np.eye(3)[None],(len(n),1,1))
    keep=(n>=3)[:,None];draw=flags[:,:,1];home=flags[:,:,0]
    raw=np.stack([home,draw,np.log(fair),delta*12,(fair-op)*12*keep,sd*30*keep,sharp*30*keep,
        direct*3,recent*3,money[:,11:14]*2*has_both,money[:,14:17]*2*enable,
        strength*recent*2,strength*draw,strength*delta*10,direct*np.sign(fair-op)*keep,
        np.maximum(.25-fair,0.)*5,draw*(fair-op)*15*keep,delta*draw*12],axis=2)
    assert np.isfinite(raw).all()
    return np.clip(raw,-3.,3.)
def calibrate(x,s,y,mask):
    valid=mask&(s['peer']>=3)
    assert valid.sum()>250
    f=features10(x,s)[valid];off=np.log(s['prob'][valid]);response=np.eye(3)[y[valid]]
    def loss(b):
        logit=off+f@b;ln=logit-logsumexp(logit,axis=1)[:,None]
        err=np.exp(ln)-response
        return -float((ln*response).sum())+250*(b@b),np.einsum('ij,ijk->k',err,f)+500*b
    result=minimize(loss,np.zeros(f.shape[2]),jac=True,method='L-BFGS-B',options={'ftol':1.e-12})
    assert result.success,result.message
    return dict(n=int(valid.sum()),last=str(max(x['at'][valid])),coef=result.x.tolist())
def forecast_correction(d,s,models,live=False):
    f=features10(d,s);months=np.array([k[:7] for k in d['at']])
    q=np.zeros_like(s['prob'])
    for m in np.unique(months):
        fit=models['live' if live else m];idx=months==m
        assert fit['last']<prior(str(min(d['at'][idx])))
        z=np.clip(f[idx]@np.asarray(fit['coef']),-.14,.14)
        q[idx]=softmax(np.log(s['prob'][idx])+z,axis=1)
    assert np.allclose(q.sum(1),1.)
    return q
def allocate(d,s,coef,live=False,budget=None):
    # 回放按开球时刻排序，实测按封存批次排序。预算永远不使用本日未来比赛和未结算盈亏。
    if budget is None:budget={}
    p=forecast_correction(d,s,coef,live)
    signal=s['sel']>=0;odds=s['price'];ev=s['ev']
    i=np.arange(len(odds));j=np.maximum(s['sel'],0)
    funded=signal&(d['fund'][:,1]>=3)
    edge_cal=p[i,j]*(1+(odds-1)*(1-LOSS9))-1.
    edge_m=s['market'][i,j]*(1+(odds-1)*(1-LOSS9))-1.
    floor=funded&(ev>=.04)
    trim=floor&(ev<.10)
    assignments={'base':signal,'liquid':funded,'floor':floor,'trim':trim,
         'risk':trim,'sizing':signal,'cal':funded&(edge_cal>=THRESHOLD),'agree':funded&(edge_m>=0.)}
    ordered=np.lexsort((d['sid'],d['at']))
    for key in KEYS10:
        a=assignments[key].astype(float)
        if key in ('sizing','risk'):
            for k in ordered:
                if not a[k]:continue
                tag=(str(d['days'][k]),key)
                left=AMOUNT-budget.get(tag,0.)
                proposed=np.clip(sqrt(1.5/(odds[k]-1.)),.5,1.)
                amount=round(min(proposed,left),6) if left>=.25 else 0.
                a[k]=amount
                budget[tag]=round(budget.get(tag,0.)+amount,6)
                assert 0<=budget[tag]<=AMOUNT
        assignments[key]=a
    assert all(not (v[~signal]>0).any() for v in assignments.values())
    return dict(stakes=np.column_stack([assignments[k] for k in KEYS10]),calprice=edge_cal,fairprice=edge_m,calprob=p)
def freeze10():
    from dev10 import old10
    plan=K/'方案与权重锁定.json'
    assert not plan.exists()
    z,g,prior9,yold=old10()
    s=infer10(z)
    for k in ['sel','price','available','prob','first','ev']:
        np.testing.assert_array_equal(s[k],prior9[k])
    train=get9('train')
    with np.load(L/'训练赛果.npz') as data: labels=dict(zip(data['sid'],data['y']))
    yt=np.array([labels[i] for i in train['sid']])
    full={k:np.concatenate([train[k],z[k]]) for k in train}
    assert len(full['sid'])==len(set(full['sid']))
    assert not set(full['sid'])&{r['sid'] for r in read(D10/'extra.gz')}
    s0=infer10(full)
    y=np.r_[yt,yold]
    coef={}
    for month in BUCKETS:
        cut='2026-05-27 12:00' if month=='2026-05' else '2026-12-13 23:00' if month=='live' else month+'-01 00:00'
        tr=full['at']<prior(cut)
        coef[month]=calibrate(full,s0,y,tr)
        assert coef[month]['last']<prior(cut)
    rule=allocate(z,s,coef)
    # 逐场比较第九轮，原始方案不得发生改变。
    net=np.where(s['sel']==yold,(s['price']-1)*.98,-1.)
    dev={}
    for j,k in enumerate(KEYS10):
        a=rule['stakes'][:,j]
        dev[k]=dict(n=int((a>0).sum()),volume=float(a.sum()),net=float(a@net),roi=float(a@net/a.sum()) if a.sum() else None)
    assert dev['base']['n']==350 and abs(dev['base']['net']-14.8232)<1.e-6
    files=[Path(__file__),K/'复算/fetch10.py',K/'扩展样本锁定.json',J/'模型锁定.json',J/'决策锁定.json',J/'旧组复核锁定.json',I/'旧组特征.npz',I/'旧组决策.npz']
    info=dict(when=now6(),development=dev,policies=KEYS10,primary=FROZEN,models=coef,dev_n=len(yold),
     description='开发资料为九代两组已知成绩7057场。新扩展比赛号与开发资料和原训练无重叠。筛选方案参考过后期月份，属于按比赛号留出的历史检验，不等于向未来时间外推。逐月校准另只用该月以前至少32小时的已知开发资料。新增检验比赛的比分不更新任何模型。',
     base='完整复现去阵容模型。最低5家有效欧赔，固定Bet 365，至少3家其他对照，开球前15分钟截断，近60分钟有更新。预计净收益不少于3%，赔率不超过8。原方案无成交证据仍可触发。',
     rule='主检验在原方向上要求最近24小时单笔金额至少50的公开主动成交至少3笔，原预估折损后收益率介于4%含至10%不含。模拟量为1.5除以赔率减一再开方，限制为0.5至1，每个午报日最多3单位，剩余额度不到0.25就停止。当日按时序分配，不因比赛结果改变。',
     tests='主指标为扣净赢2%后的净收益率和按午报日峰谷最大回撤。对照等额与相同总投入尺度，报告按连续7日分块重采样20000次的95%区间，配对差同抽。另报告复价同批、复价缺失全亏、折损5%、去盈利最大日、三段收益和原方案。除主比较外均为探索性。不得按本组结果更换主指标。',
     stability='历史证据须同时满足主方案收益率和相对原方案收益率差的区间下限大于0、同投入回撤更低、3个时段净额均正、复价后收益为正。真实实测另外结算，历史不能代替前瞻。前瞻实测首次复核计划在主方案至少100笔完场且覆盖至少60个不同午报日之后，若不足继续留存。',
     files={str(f.relative_to(K.parent)):digest(f) for f in files})
    commit10(plan,info)
    print(info['when'],[(m,v['n']) for m,v in coef.items()])
    print(dev)
def locked10():
    a=rd(K/'方案与权重锁定.json')
    for f,h in a['files'].items():
        if digest(K.parent/f)!=h:raise ValueError('封存发生变化 '+f)
    assert list(a['policies'])==list(KEYS10) and a['primary']==FROZEN
    return a['models']
if __name__=='__main__':freeze10()
