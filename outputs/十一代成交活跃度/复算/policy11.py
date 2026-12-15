"""独立预算的实验，复现十代方向置零探索。月度历史拟合从外部传入只用既往标签的权重。"""
from input11 import *
from model10 import *
from score10 import ratio,interval,blocks10,daytable,equity,paired10,norm
RULES={'signed':'保留买卖方向','active':'仅用成交活跃度','spread':'活跃度＋分散风险'}
PLAN11=ROOT/'方案锁定.json'
LIVE=ROOT/'实测'
def infer11(z,fit=None):
    x,w=no_line(z)
    if fit is None:return infer10(z)
    assert fit['mode']=='no_line' and fit['excluded']==KEY9
    assert fit['last']<prior(str(min(x['at'])))
    time9(x)
    p,m,n=probs9(x,fit)
    col=ORDER.index(KEY9);prices=x['book'][:,col]
    keep=(n>=3)&(prices.min(1)>1)&x['eligible']
    roi=p*(1.+(prices-1)*.98)-1
    idx=np.arange(len(p))
    candidate=np.where((prices>1)&(prices<=8),roi,-np.inf).argmax(1)
    act=keep&(roi[idx,candidate]>=.03)&(prices[idx,candidate]<=8)
    return dict(prob=p,market=m,first=first9(x,p),peer=n,available=keep,
      sel=np.where(act,candidate,-1),price=np.where(act,prices[idx,candidate],0.),
      ev=np.where(act,roi[idx,candidate],0.),quote=np.where(act,x['qtime'][:,col],''),
      delay=np.where(act,x['delay'][idx,col,candidate],0.))
def reserve(used,day,lg,rule,amount):
    for group in ('*',str(lg)):
        key=(day,rule,group)
        used[key]=round(used.get(key,0.)+float(amount),6)
        assert used[key]<=3 and not (rule=='spread' and group!='*' and used[key]>1.)
def apply11(d,leagues,fit=None,used=None):
    if used is None:used={}
    assert len(leagues)==len(set(d['sid']))==len(d['at']) and (d['n']>=5).all()
    muted=d['fund'].copy();muted[:,5:]=0.
    active=infer11(d|{'fund':muted},fit)
    signed=infer11(d,fit)
    out={}
    for name in RULES:
        r=signed if name=='signed' else active
        a=np.zeros(len(leagues))
        for i in np.lexsort((d['sid'],d['at'])):
            if r['sel'][i]<0:continue
            date0=str(d['days'][i]);lg=str(leagues[i])
            left=round(3.-used.get((date0,name,'*'),0.),6)
            if name=='spread':
                if d['fund'][i,1]<3:continue
                left=min(left,round(1.-used.get((date0,name,lg),0.),6))
            if left<.25:continue
            a[i]=round(min(left,1.,max(.5,sqrt(1.5/(r['price'][i]-1.)))),6)
            reserve(used,date0,lg,name,a[i])
        out[name]=r|dict(a=a)
    return out
def lock11():
    locked10()
    assert not PLAN11.exists()
    checked=[Path(__file__),ROOT/'采集范围.json',K/'复算/neutral10.py',K/'复算/model10.py',
             K/'方案与权重锁定.json',J/'模型锁定.json',D10/'球队对照.json',I/'技术历史.gz',J/'复算/pre9.py']
    commit10(PLAN11,dict(when=now6(),policy=RULES,primary='active',against='signed',scope='旧两组只追查盈利集中。新增早期组用九代原训练池中月初之前至少32小时的比赛逐月重训，同月冻结，只检验1至5月，12月另作背景。原固定权重只用于真实前瞻和旧组。',
      simulation='无阵容、去伤停。保留大额成交笔数、两个时段的成交活跃程度，估值时将买卖方向列全部置零。原条件允许无成交。与原有方向方案同样的3%门槛、赔率上限8、净赢折损2%、每场至多一项、金额随赔率变化、每天最多3单位。额外分散组要求至少3笔且同一赛事编号每日不超过1单位。午报日从北京时间12点开始。每日按先后顺序，先到先用。',
      evidence='历史按开赛前15分钟和10分钟同公司报价。真实前瞻只接收锁定后新采集的观测，10至20分钟子组单列。5至7分钟后同场同项复核。每日波动用7日循环块重采样2万次，比较三项规则的净收益率、每100投入的日末回撤和配对差。主规则需收益率和与原方向差值区间下限都正、等总量回撤下降、剔除最佳月后和复价后均正，才认为历史支持。真实实测满100笔且60个有结算的午报日首次复核。无真实下注。',
      files={str(f.relative_to(ROOT.parent)):digest(f) for f in checked}))
def verified11():
    p=rd(PLAN11)
    for f,h in p['files'].items():
        if digest(ROOT.parent/f)!=h:raise ValueError('规则或数据已改变 '+f)
    locked10()
    return p
if __name__=='__main__':
    lock11();print(verified11()['when'])
