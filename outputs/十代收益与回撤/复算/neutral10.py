"""事后探索。只把既有方向置零对照与原筛选风险控制结合，不搜索参数。"""
from score10 import *
from dev10 import old10
from collections import defaultdict


def inspect_combination(d, y, label):
    cash=d['fund'].copy()
    cash[:,5:]=0.
    muted=d | {'fund':cash}
    s=infer10(muted)
    s['stakes']=allocate(muted,s,locked10())['stakes']
    raw=infer10(d)
    raw['stakes']=allocate(d,raw,locked10())['stakes']
    port={'mix':individual(s,y,'sizing'),'unscaled':individual(s,y,'base'),
          'signed':individual(raw,y,'sizing')}
    all_rows=np.ones(len(y),bool)
    summary={k:metrics(d,raw if k=='signed' else s,v,all_rows,True) for k,v in port.items()}
    v=port['mix']
    days=defaultdict(float);path=defaultdict(float);months=defaultdict(float);rows=[]
    for j in np.lexsort((d['sid'],d['at'])):
        if s['sel'][j]<0:continue
        date=str(d['days'][j])
        remain=round(3-days[date],6)
        odd=s['price'][j]
        a=round(min(remain,1.,max(.5,math.sqrt(1.5/(odd-1)))),6) if remain>=.25 else 0.
        assert a==v['a'][j]
        if not a:continue
        days[date]+=a
        hit=y[j]==s['sel'][j]
        pnl=((odd-1)*.98 if hit else -1.)*a
        assert abs(pnl-v['net'][j])<1.e-7 and days[date]<=3.0000001
        path[date]+=pnl;months[date[:7]]+=pnl
        rows.append([label,d['sid'][j],d['at'][j],date,int(d['fund'][j,1]),LABELS[s['sel'][j]],
           odd,a,LABELS[y[j]],pnl,s['delay'][j] if v['valid'][j] else None,
           v['second'][j] if v['valid'][j] else None])
    peak=dd=balance=0.
    for day in sorted(path):
        balance+=path[day];peak=max(peak,balance);dd=max(dd,peak-balance)
    assert abs(dd-summary['mix']['dd'])<1.e-6 and abs(balance-summary['mix']['net'])<1.e-6
    assert len(rows)==summary['mix']['n']
    best=max(months,key=months.get)
    dates=np.asarray([a[:7] for a in d['days']])
    summary.update(n=len(y),best=best,monthly=dict(months),
      rest=metrics(d,s,v,dates!=best),paired=paired10(d,port,'mix','signed'))
    return summary,rows


def run():
    orig,_,_,yo=old10()
    _,new,_=unseal10()
    rows,_,_=inputs10();_,yn=results(rows)
    assert not set(orig['sid'])&set(new['sid'])
    out={'purpose':'看到扩展结果后的单项探索。原始方向特征置零，保留成交笔数和早晚时段差异，结合原筛选及日限额。未重新拟合。结果不用于替换预设主检验。'}
    lines=[]
    for tag,d,y,name in [('开发组',orig,yo,'开发复核.json'),('新增组',new,yn,'扩展检验.json')]:
        stats,table=inspect_combination(d,y,tag)
        ref=rd(K/name)['report']['sizing']
        for key in ('n','roi','dd','net','after'):
            assert abs(stats['signed'][key]-ref[key])<1.e-7
        if tag=='新增组':
            control=rd(K/'成交方向与盈亏归因.json')['base']['neutral']
            for key in ('n','roi','dd','net','after'):
                assert abs(stats['unscaled'][key]-control[key])<1.e-7
        out[tag]=stats;lines.extend(table)
        print(tag,{k:stats['mix'][k] for k in ['n','net','roi','dd100','ci','after','worst']},
              stats['best'],stats['rest']['roi'],stats['paired'])
    commit10(K/'成交时段与风险控制.json',out)
    to_csv(K/'成交时段探索明细.csv',['分组','比赛号','开球','午报日','成交笔数','方向','报价','模拟量','赛果','模拟净额','复价','复价净额'],lines)


if __name__=='__main__':run()
