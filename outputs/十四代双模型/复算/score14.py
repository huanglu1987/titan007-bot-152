"""封存后按相同公司的同一截面结算。三个方向只能取一个，弃选留空。"""
from returns14 import *
from collections import Counter

def check_lock():
    lock=rd(F/'模拟封存.json')
    assert digest(F/'方案.json')==lock['rule']
    rule=rd(F/'方案.json')
    for k,h in rule['code'].items():assert digest(F/'复算'/k)==h
    for k,h in rule['input_hash'].items():assert digest(B/k)==h
    for tag,v in lock['periods'].items():
        assert digest(F/'权重'/(tag+'.json'))==v['model']
        assert digest(B/(tag+'决策.npz'))==v['sealed']
    return lock

def outcome():
    a=dict(np.load(B/'独立赛果.npz'))
    a['A']=bot12.first(a['prob'])
    # 另作 13.1 首选对照，不将该赛果信号用于任何收益筛选。
    previous={int(r['比赛ID']):r for r in textrows(D/'专项校准逐场.csv')}
    other=[previous[k] for k in a['sid']]
    assert [r['十二代'] for r in other]==[LABELS[j] for j in a['A']]
    a['A13']=np.array([LABELS.index(r['13.1']) for r in other])
    a['low']=np.array([LABELS.index(r['最低项']) if r['最低项'] in LABELS else -1 for r in other])
    a['high']=np.array([float(r['最低平均初赔'])>=2.4 for r in other])
    return a

def ratio(x,y):
    return float(x/y) if y else None
def label(k): return LABELS[k] if k>=0 else ''
def pnl(pick,q,y,cost=COST):
    sel=np.flatnonzero(pick>=0)
    p=q[sel,pick[sel]]
    assert (p>1).all()
    net=np.zeros(len(y))
    net[sel]=np.where(pick[sel]==y[sel],(p-1)*(1-cost),-1.)
    return net
def daily(day,gain):
    return np.bincount(np.unique(day,return_inverse=True)[1],weights=gain)
def limits(days,gain,base):
    diff=gain-base
    sums=np.stack([daily(days,v) for v in (np.ones(len(days)),gain,diff)],1)
    rng=np.random.default_rng(141214)
    boots=sums[rng.integers(len(sums),size=(4000,len(sums)))].sum(1)
    return np.quantile(boots[:,1:]/boots[:,:1],[.025,.975],axis=0).T.tolist()

def results(picks,price,y,day,mask,a,fee=COST,ci=False):
    rows=mask&(picks>=0)
    n=int(rows.sum())
    hit=picks[rows]==y[rows]
    gain=pnl(picks[rows],price[rows],y[rows],fee)
    byday=daily(day[rows],gain)
    balance=np.r_[0.,byday.cumsum()]
    dd=float((np.maximum.accumulate(balance)-balance).max())
    ans=dict(n=n,days=len(byday),right=int(hit.sum()),accuracy=ratio(hit.sum(),n),
        net=round(float(gain.sum()),8) if n else None,roi=ratio(gain.sum(),n),dd=round(dd,8) if n else None,
        change=int((picks[rows]!=a['A'][rows]).sum()),low=int((picks[rows]==a['low'][rows]).sum()),
        counts=np.bincount(picks[rows],minlength=3).tolist(),best_day=float(byday.max()) if n else None)
    if n and ci:
        ref=pnl(a['A'][rows],price[rows],y[rows],fee)
        ans['ci'],ans['delta_ci']=limits(day[rows],gain,ref)
        ans['delta']=float((gain-ref).mean())
    return ans
def collect(tag):
    d=load14(tag)
    z=dict(np.load(B/(tag+'决策.npz')))
    assert np.array_equal(d['sid'],z['sid'])
    return d,z
def evaluate(timing,d,z,s,a,use):
    y,day=s['y'],d['day']
    can=eligible(d['quotes'])
    price=d['quotes'][:,COL]
    b=z['pick']; mask=b>=0
    out=dict(total=int(use.sum()),priced=int((use&can).sum()),
       accuracy={k:dict(right=int((a[k][use]==y[use]).sum()),n=int(use.sum()),acc=ratio((a[k][use]==y[use]).sum(),use.sum())) for k in ('A','A13')})
    for name,p in [('A',a['A']),('A13',a['A13']),('同场A',np.where(mask,a['A'],-1)),('同场A13',np.where(mask,a['A13'],-1)),
       ('参考价',z['reference']),('限额前',z['signal']),('B',b)]:
        out[name]=results(p,price,y,day,use&can,a,ci=name=='B')
    out['费用5%']=results(b,price,y,day,use,a,.05)
    if timing=='临场':
        ok=use&(s['delay']>1).all(1)
        out['延后同场原价']=results(b,price,y,day,ok,a)
        out['延后5分钟']=results(b,s['delay'],y,day,ok,a)
    return out

def explain(off,can,signal,pick):
    if off:return '预热期'
    if not can:return '缺同期报价'
    if signal<0:return '未过门槛'
    if pick<0:return '限额跳过'
    return '纳入模拟'

def detail(tag,d,z,s,a):
    at=d['at']; can=eligible(d['quotes']);q=d['quotes'][:,COL]
    y=s['y'];b=z['pick'];sig=z['signal']
    a_net=pnl(np.where(can,a['A'],-1),q,y)
    b_net=pnl(b,q,y)
    del_ok=(s['delay']>1).all(1)&(b>=0)
    delayed=pnl(np.where(del_ok,b,-1),s['delay'],y)
    with (F/(tag+'逐场.csv')).open('w',encoding='utf-8-sig',newline='') as file:
        w=csv.writer(file)
        w.writerow(['比赛ID','开球时间','午报日','赛事','主队','客队','分期','初赔公司','最低项','赛果',
            'A主胜概率','A平局概率','A客胜概率','A首选','13.1对照','同期参考公司数','主胜价','平局价','客胜价','A模拟净收益',
            'B主胜估算','B平局估算','B客胜估算','B主胜折后','B平局折后','B客胜折后','限额前','筛选状态','B方向','B模拟净收益',
            '同场A净收益','延后5分钟报价','延后5分钟净收益'])
        init=valid(d['opening']).sum(1)
        nref=valid(d['quotes'][:,1:]).sum(1)
        for i,k in enumerate(d['sid']):
            off=at[i]<'2026-05'
            phase='预热' if off else '检验' if at[i]>=HOLD else '开发'
            item=[k,at[i],d['day'][i],*a['meta'][i],phase,init[i],label(a['low'][i]),label(y[i]),
               *a['prob'][i],label(a['A'][i]),label(a['A13'][i]),nref[i],
               *(q[i] if can[i] else ['']*3),round(a_net[i],8) if can[i] else '',
               *[round(v,8) if np.isfinite(v) else '' for v in [*z['est'][i],*z['score'][i]]],
               label(sig[i]),explain(off,can[i],sig[i],b[i]),label(b[i]),round(b_net[i],8) if b[i]>=0 else '',
               round(a_net[i],8) if b[i]>=0 else '']
            if tag=='临场' and del_ok[i]:item.extend([s['delay'][i,b[i]],round(delayed[i],8)])
            else:item.extend(['',''])
            w.writerow(map(csv_safe,item))
def main():
    check_lock()
    a=outcome()
    s=dict(np.load(B/'结算.npz'))
    report={}
    with (F/'按月对照.csv').open('w',encoding='utf-8-sig',newline='') as file:
        w=csv.writer(file)
        w.writerow(['时点','开球月份','分期','策略','合格场数','可计价','模拟场数','命中','净收益','净收益率','月内最大回撤','与A不同'])
        for tag in TIMES:
            d,z=collect(tag)
            assert np.array_equal(d['sid'],a['sid']) and np.array_equal(d['sid'],s['sid'])
            at=d['at'];dev=at>='2026-05';held=at>=HOLD
            periods={'开发':dev&~held,'检验':held,'检验高赔':held&a['high'],'检验其他':held&~a['high'],'5月起':dev}
            info={name:evaluate(tag,d,z,s,a,mask) for name,mask in periods.items()}
            info['历史A核对']=results(a['A'],d['quotes'][:,COL],s['y'],d['day'],eligible(d['quotes'])&(s['original_noon'] if tag=='午间' else True),a)
            info['月度']={}
            for month in range(5,13):
                dt=f'2026-{month:02}'
                use=np.char.startswith(at,dt)
                snap=evaluate(tag,d,z,s,a,use)
                info['月度'][dt]=snap
                for key,row in snap.items():
                    if isinstance(row,dict) and 'roi' in row:
                        w.writerow([tag,dt,'开发' if month<10 else '检验',key,snap['total'],snap['priced'],row['n'],row['right'],
                            row['net'],row['roi'],row['dd'],row['change']])
            detail(tag,d,z,s,a)
            report[tag]=info
            print(tag,info['检验']['accuracy'],info['历史A核对'])
            for name in ('开发','检验','检验高赔','检验其他'):
                snap=info[name]
                print(name,snap['priced'],[(k,r['n'],round(r['roi']*100,2) if r['n'] else None,r['dd']) for k,r in snap.items() if isinstance(r,dict) and 'roi' in r])
            print('检验B',info['检验']['B'])
    save(F/'分期结果.json',report)
if __name__=='__main__':main()
