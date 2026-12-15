"""只评分。检验集不参与阈值选择。每一条推算出的收益可与逐场明细对照。"""
from freeze8 import *
from functools import lru_cache
from scipy.stats import binomtest
NAMES={'odds':'全选最低初赔','base':'正式3.1重建','seven':'七代','noon':'八代午间','top':'八代最高概率','wide':'八代扩大首平',
 'bare':'去阵容与成交','noxi':'去阵容','noflow':'去成交','near':'增加临场成交','scenario':'另加回看名单'}
@lru_cache(None)
def weights(n):
    return np.random.default_rng(20261213).multinomial(n,np.full(n,1/n),20000).astype(float)
def ratio(a,b):return float(a/b) if b else None
def bounds(a):
    good=a[np.isfinite(a)]
    if not len(good):return None
    return np.quantile(good,[.025,.975]).tolist()
def daily(days,values):
    t,j=np.unique(days,return_inverse=True)
    return t,np.column_stack([np.bincount(j,weights=z,minlength=len(t)) for z in values])
def compare(d,y,m,new,old):
    a,b=new[m],old[m];target=y[m]
    n,mat=daily(d['days'][m],[a==target,b==target,np.ones(len(a)),(a==1)&(target==1),a==1,(b==1)&(target==1),b==1])
    h,g,t,m1,n1,m0,n0=(weights(len(n))@mat).T
    with np.errstate(invalid='ignore',divide='ignore'):
        return dict(acc=bounds(100*h/t),diff=bounds(100*(h-g)/t),draw=bounds(100*m1/n1),draw_diff=bounds(100*(m1/n1-m0/n0)))
def inputs():
    x=load8();r=list(read(A/'无比分字段.gz'))
    d=cut6(with_late(x,r),x['at']>=TEST)
    rows=[v for v in r if v['at']>=TEST]
    am,opts,keys=reopen(False);pm,late,other=reopen(True)
    np.testing.assert_array_equal(d['sid'],am['sid']);np.testing.assert_array_equal(am['sid'],pm['sid'])
    np.testing.assert_array_equal(d['sid'],[v['sid'] for v in rows])
    assert len(rows)==len(set(d['sid'])) and (d['n']>=5).all() and all(set(v).isdisjoint({'hg','ag','y'}) for v in rows)
    # 用相同的报价和模型完整复算封存的价格及选择，打分前逐项核对。
    noon=prices8(rows);near=prices8(rows,'near',{v['sid']:v for v in read(A/'临场报价.gz')})
    plan=json.loads((P/'收益规则.json').read_text());c=json.loads((P/'十月验证.json').read_text())['primary']
    for k in OMIT:
        t=pm if k in ('near','scenario') else am
        x=predict8(d,json.loads((P/(k+'.json')).read_text()),c['scale'])
        np.testing.assert_allclose(x,t['p_'+k],atol=1e-12)
        np.testing.assert_array_equal(guarded(d,x,c),t['b_'+k])
    for z,opt,book,close in [(am,opts,noon,False),(pm,late,near,True)]:
        for k,(pick,odds,idx,ev,p) in strategies8(d,opt,book,plan,close).items():
            np.testing.assert_array_equal(pick,z['t_'+k]);i=np.flatnonzero(pick>=0)
            np.testing.assert_allclose(odds[i,pick[i]],z['o_'+k][i])
            np.testing.assert_allclose(ev[i,pick[i]],z['v_'+k][i])
    check=json.loads((H/'延迟核价锁定.json').read_text())
    assert check['quotes']==digest(A/'午间延迟核价.gz') and check['source']==digest(H/'午间锁定.json') and check['code']==digest(H/'复算/confirm8.py')
    after={v['sid']:v for v in read(A/'午间延迟核价.gz')}
    for k in ['ref','poolfit','pool','primary']:
        for i in np.flatnonzero(am['t_'+k]>=0):
            v=after[rows[i]['sid']];cid=ORDER[am['c_'+k][i]]
            if v.get('check',{}).get(cid)!=rows[i]['snapshot'][cid] or cid not in v.get('delay',{}):continue
            q=v['delay'][cid];assert v['check'][cid][3]<=q[3]<rows[i]['batch']+' 12:05'<rows[i]['at']
            am['d_'+k][i]=q[am['t_'+k][i]]
    return d,rows,opts|late,am|pm,keys+other,noon,near
def book_detail(z,k,y):
    pick=z['t_'+k];price=z['o_'+k];delay=z['d_'+k]
    yes=pick>=0;right=pick==y;seen=yes&(delay>1)
    raw=np.where(yes,np.where(right,price-1,-1),0.)
    adjusted=np.where(right,(price-1)*(1-COST),raw)
    deferred=np.where(seen,np.where(right,(delay-1)*(1-COST),-1.),0.)
    np.testing.assert_allclose(adjusted,profit(y,pick,np.repeat(price[:,None],3,axis=1)),atol=1e-11)
    return yes,right,raw,adjusted,seen,deferred
def financial(d,z,y,k,m,ci=False):
    yes,right,raw,cash,seen,deferred=[x[m] for x in book_detail(z,k,y)]
    p=z['t_'+k][m];s=d['fav'][m]
    n=int(yes.sum());w=int(right.sum())
    days,ts=daily(d['days'][m],[yes,cash,raw,seen,deferred])
    cum=np.r_[0,np.cumsum(ts[:,1])]
    dd=np.maximum.accumulate(cum)-cum
    base=np.sum(cash);gross=raw.sum()
    q=cash[yes];mx=0;run=0
    for t in q:
        run=0 if t>0 else run+1;mx=max(run,mx)
    entry=dict(n=n,w=w,qualifying=len(p),active=int(sum(ts[:,0]>0)),win=ratio(w,n),rate=ratio(n,len(p)),
        net=float(base),gross=float(gross),roi=ratio(base,n),grossroi=ratio(gross,n),dd=float(max(dd)),worst=float(min(ts[:,1])),
        losing=mx,positive=int(sum(ts[:,1]>0)),draw=int(sum(p==1)),drawhit=int(sum(right&(p==1))),
        under=int(sum(yes&(s>=0)&(p!=s))),same=int(sum(yes&(s>=0)&(p==s))),
        delayed=int(seen.sum()),before=ratio(cash[seen].sum(),seen.sum()),after=ratio(deferred.sum(),seen.sum()),
        changed=int(sum(seen&(abs(z['d_'+k][m]-z['o_'+k][m])>1e-6))),
        removebest=ratio(base-max(ts[:,1]),n-ts[np.argmax(ts[:,1]),0]),
        expectation=ratio(z['v_'+k][m].sum(),n),churn=float((cash-raw).sum()),ci=None)
    if ci and n:
        stakes,net,*_=(weights(len(days))@ts).T
        entry['ci']=bounds(net[stakes>0]/stakes[stakes>0])
    return entry
def score8():
    d,rows,opts,z,strategies,noon,near=inputs()
    goals,y=results(rows);m=d['group']=='八代新抽';b=bands(d)
    allm=np.ones(len(rows),bool)
    info=coverage(d)
    info.update(主力动态=(d['prevxi'][:,:,4]>0).all(1),英超核心=(d['core'][:,:,0]>0).all(1),
        英超有核心伤停=d['core'][:,:,2].sum(1)>0,回看名单=(d['retro'][:,:,4]>0).all(1),
        临场至少三笔=d['near'][:,1]>=3,临场双时段=(d['near'][:,1]>=3)&(d['near'][:,3]>0)&(d['near'][:,4]>0),
        临场三家报价=near['n']>=3,午间报价=noon['n']>=1,固定公司=z['t_first']>=0)
    info['名单及成交']=info['回看名单']&info['临场至少三笔']
    info['英超核心及成交']=info['英超核心']&info['至少三笔']
    info['可比三项']=info['名单及成交']&info['临场三家报价']
    info['核心伤停及成交']=info['英超有核心伤停']&info['至少三笔']
    masks={'全部':allm,'七代样本':~m,'本次新抽':m,'去掉存档':d['group']!='存档','12月':d['days']>='2026-12-01',
           '11月':d['days']<'2026-12-01',**{k:b==i for i,k in enumerate(PRICE_BANDS)},
           **{'差值'+k:gaps(d)==i for i,k in enumerate(DIST_BANDS)},
           **{k:info[k] for k in ['主力动态','英超核心','英超有核心伤停','至少三笔','临场至少三笔','回看名单','名单及成交','可比三项','英超核心及成交','核心伤停及成交']}}
    final={};table=[];ftable=[];control=opts['seven'][1]
    for name,mask in masks.items():
        if not mask.any():continue
        print(name,int(mask.sum()),flush=True)
        report=dict(accuracy={},finance={},coverage={k:int(v[mask].sum()) for k,v in info.items()})
        for k,(prob,pick) in opts.items():
            z0=measures(d,y,prob,pick,mask,control)
            report['accuracy'][k]=z0
            table.append([name,NAMES[k]]+[z0[u] for u in ['n','hit','acc','valid','align','agreement','selected','hit_draw','draws','precision','recall',
                 'teams','lost','pick_opp','hit_opp','precision_opp','recall_opp','changed','gain','loss','delta','logloss','brier']])
        for k in strategies:
            r=financial(d,z,y,k,mask,ci=name in ['全部','本次新抽','七代样本'] or k=='ref')
            report['finance'][k]=r
            ftable.append([name,POLICY[k]]+[r[j] for j in ['qualifying','n','rate','w','win','active','under','draw','drawhit','gross','grossroi','net','roi','dd',
                    'worst','losing','positive','expectation','delayed','changed','before','after','removebest']]+(r['ci'] or [None,None]))
        if name in ['全部','本次新抽','七代样本','去掉存档',*PRICE_BANDS]:
            report['CI']=compare(d,y,mask,opts['noon'][1],control)
        final[name]=report
    save(H/'回测结果.json',final)
    to_csv(H/'分档与消融.csv',['样本','方案','场次','正确','准确率%','唯一最低项','选最低赔','低赔一致率%','首平','平对','实际平','首平命中率%','平局召回率%','有低赔球队','低赔方直接输','选对方','选对方命中','选对方命中率%','直接输球召回率%','与七代不同','改对','改错','净增','对数损失','Brier'],table)
    to_csv(H/'收益与回撤.csv',['样本','策略','合格场次','模拟笔数','参与比例','命中','命中比例','涉及日数','不同于低赔','选平','平对','未折损净额','未折损ROI','折损后净额','折损后ROI','日末最大回撤','最差日净额','最长连续未中','正收益日','模型估算ROI','延迟同场数','5分钟变价数','核价前ROI','延迟ROI','去最好日ROI','ROI区间低','ROI区间高'],ftable)
    ledger=[];matches=[]
    for j,r in enumerate(rows):
        hot=d['fav'][j]
        meta=[r['batch'],r['at'],r['sid'],d['group'][j],r['league'],r['home'],r['away'],int(d['n'][j]),round(min(d['prices'][j]),6),
              PRICE_BANDS[b[j]],LABELS[hot] if hot>=0 else '并列',f'{goals[j,0]}-{goals[j,1]}',LABELS[y[j]]]
        matches.append(meta+[LABELS[opts[k][1][j]] for k in ['base','seven','noon','near','scenario']]+list(np.round(opts['noon'][0][j],7))+
             [int(info[k][j]) for k in ['主力动态','英超核心','英超有核心伤停','至少三笔','临场至少三笔','回看名单','固定公司']]+[LABELS[z['t_ref'][j]] if z['t_ref'][j]>=0 else '不参与'])
        for k in strategies:
            a=z['t_'+k][j]
            if a<0:continue
            quote=z['o_'+k][j];delay=z['d_'+k][j]
            hit=a==y[j]
            ledger.append(meta+[POLICY[k],EU[ORDER[z['c_'+k][j]]],z['s_'+k][j],LABELS[a],quote,z['q_'+k][j],z['v_'+k][j],
               int(hit),quote-1 if hit else -1,(quote-1)*(1-COST) if hit else -1,delay or None,((delay-1)*(1-COST) if hit else -1) if delay else None])
    fields=['午报日','开球','比赛ID','组别','联赛','主队','客队','初赔有效公司','最低平均初赔','档位','最低项','常规比分','赛果']
    to_csv(H/'全部合格逐场.csv',fields+['3.1重建','七代','八代午间','增加临场成交','另加回看名单','主胜','平局','客胜','过去阵容变化','英超核心状态','核心有伤停','午间成交达标','临场成交达标','回看首发齐备','固定公司报价合规','固定公司收益策略'],matches)
    to_csv(H/'模拟流水.csv',fields+['策略','参考公司','报价时间','所选项','参考赔率','概率','预期回报率','命中','原始净收益','折损后净收益','延迟报价','延迟折损后净收益'],ledger)
    out=[]
    for k in strategies:
        yes,right,raw,cash,seen,deferred=book_detail(z,k,y)
        days,ts=daily(d['days'],[yes,right,raw,cash])
        path=np.r_[0,np.cumsum(ts[:,-1])]
        for i,day in enumerate(days):
            out.append([POLICY[k],day,int(ts[i,0]),int(ts[i,1]),*ts[i,2:],path[i+1],max(path[:i+2])-path[i+1]])
    to_csv(H/'逐日盈亏.csv',['策略','午报日','场次','命中','原始净额','折损后净额','累计','距前高回撤'],out)
    print('评分完毕',now6(),flush=True)
if __name__=='__main__':score8()
