"""仅读已封存首选，按赛程身份连接常规时间赛果。"""
from freeze7 import *
from evaluate6 import results,measures,warnings,intervals,count,pct,alert,boot,describe
from judge import to_csv
from scipy.stats import rankdata
from copy import deepcopy
def windows(d):
    new=d['group']=='新抽'; archive=d['group']=='存档'
    return {'全部合格':np.ones(len(new),bool),'新抽检验':new,'原主样本':(~new)&(~archive),'旧存档':archive,'原七千余场':~new,'合并不含旧存档':~archive}
def subs(d):
    low=np.round(d['prices'].min(1),10);grp=band(d)
    return {'全赔率':np.ones(len(low),bool),'专项':grp,'1.50至低于1.60':grp&(low<1.6),'1.60至低于1.70':grp&(low>=1.6)&(low<1.7),
            '1.70至低于1.80':grp&(low>=1.7),'主队低赔':grp&(d['fav']==0),'客队低赔':grp&(d['fav']==2),
            '有两段成交':grp&coverage(d)['两段均有成交'],'有历史首发':grp&coverage(d)['过往首发'],
            '两段成交与首发均有':grp&coverage(d)['过往首发']&coverage(d)['两段均有成交']}
def signals(d):
    a=coverage(d)
    return a|{'历史首发且有双时段成交':a['过往首发']&a['两段均有成交'],
       '历史伤停且有双时段成交':a['既往伤停']&a['两段均有成交'],
       '首发伤停xG且双时段成交':a['既往伤停']&a['两段均有成交']&a['预期进球'],
       '上述均有且有午前英超出勤':a['既往伤停']&a['两段均有成交']&a['预期进球']&a['英超出勤']}
def prior7(d):
    full=load7();old=original(full);sel=old['at']>=TEST
    np.testing.assert_array_equal(old['sid'][sel],d['sid'])
    return cut6(old,sel)
def warn7(d,y,opts,mask,draw):
    i,f,u,ok=view(d);assert (ok[mask]).all()
    chosen={}
    for k,(p,first) in opts.items():
        risk=p[:,1] if draw else p[i,u]
        flags=alert(d,np.repeat(risk[:,None],3,axis=1),mask)
        chosen[k]=flags
    actual=(y==1 if draw else y==u)&mask
    assert len(set(count(a) for a in chosen.values()))==1
    ref=chosen['six'];stats={}
    for k,flag in chosen.items():
        found=count(flag&actual);n=count(flag)
        tp=count(actual)
        candidate=np.where(flag,1 if draw else u,opts['six'][1])
        swap=count(mask&(candidate==y))-count(mask&(opts['six'][1]==y))
        out=dict(alerts=n,hit=found,total=tp,precision=pct(found,n),recall=pct(found,tp),flipnet=swap,
               gain=count(flag&~ref&actual),miss=count(ref&~flag&actual),favwin=count(flag&(y==f)),tie=count(flag&(y==1)),away=count(flag&(y==u)))
        if k in ('main','old','noextra') and n>0:
            out['diff_ci']=boot(d['days'][mask],[a[mask] for a in (flag&actual,flag,ref&actual,ref)])
        stats[k]=out
    return stats,chosen
def group_result(d,old,y,opts,mask,full=False):
    if not mask.any():return {}
    ref=opts['six'][1]
    stats={}
    for k,(p,first) in opts.items():
        t=measures(d,y,p,first,mask,ref)
        truth=y[mask]==1
        t.update(auc_draw=float(roc_auc_score(truth,p[mask,1])) if len(set(truth))>1 else None)
        stats[k]=t
    out=dict(perf=stats,n=count(mask),batches=len(set(d['days'][mask])))
    if full:
        out['coverage']={name:{k:count(a&mask) for k,a in signals(z).items()}|dict(成交笔数=int(z['cash'][mask,1].sum())) for name,z in [('六代',old),('七代',d)]}
        out['ci']={k:intervals(d['days'][mask],y[mask],d['fav'][mask],ref,opts[k][1][mask]) for k in ('main','bold','wide')}
        if band(d)[mask].all():
            out['loss_alert']=warn7(d,y,opts,mask,False)[0]
            out['draw_alert']=warn7(d,y,opts,mask,True)[0]
    return out
def full_csv(d,old,y,opts,goals,rows,flags):
    main=opts['main'][1];six=opts['six'][1]
    i,f,u,ok=view(d);region=band(d)
    base_sign=signals(old);curr=signals(d)
    h=['比赛号','北京时间','午报日','来源','联赛','主队','客队','有效初赔家数','亚盘家数','初赔胜','初赔平','初赔负','最低初赔','差距','最低项','专项','正赛比分','赛果','低赔球队直接输球',
       '3.1首选','五代补充首选','六代首选','七代专项首选','七代命中','相对六代净命中','专项扩大首选','全范围扩大首选','七代主胜概率','七代平概率','七代客胜概率','六代输球概率','七代输球概率',
       '六代历史首发','七代历史首发','六代历史伤停','七代历史伤停','英超午前状态','六代两段成交','七代两段成交','成交笔数','前段笔数','后段笔数','合约主方向变化','合约平方向变化','合约客方向变化',
       '六代输球预警','七代输球预警','六代平局预警','七代平局预警','专项证据数','两队历史xG','对手胜且预警','平局且预警']
    z=[];why=np.zeros(len(main),int);why[region]=flags
    loss=warn7(d,y,opts,region,False)[1];draw=warn7(d,y,opts,region,True)[1]
    for j,r in enumerate(rows):
        p=d['prices'][j];low,_,_,gap,*_=describe(p)
        def name(k):return LABELS[opts[k][1][j]]
        def value(v):return int(v) if region[j] else ''
        def prob(k):return round(float(opts[k][0][j,u[j]]),8) if ok[j] else ''
        v=d['cash'][j]
        data=[r['sid'],r['at'],r['batch'],d['group'][j],r['league'],r['home'],r['away'],d['n'][j],d['count'][j],
              *np.round(p,6),low,gap,LABELS[d['fav'][j]] if d['fav'][j]>=0 else '并列',int(region[j]),
              f'{goals[j,0]}-{goals[j,1]}',LABELS[y[j]],int(y[j]==u[j]) if ok[j] else '',name('base'),name('five'),name('six'),name('main'),
              int(main[j]==y[j]),int(main[j]==y[j])-int(six[j]==y[j]),name('bold'),name('wide'),
              *np.round(opts['main'][0][j],8),prob('six'),prob('main'),
              *[int(t[k][j]) for k in ('过往首发','既往伤停') for t in (base_sign,curr)],int(curr['英超出勤'][j]),
              int(base_sign['两段均有成交'][j]),int(curr['两段均有成交'][j]),
              *([int(v[k]) for k in (1,3,4)] if v[0] else ['']*3),*(np.round(v[11:14],6) if curr['两段均有成交'][j] else ['']*3),
              value(loss['six'][j]),value(loss['main'][j]),value(draw['six'][j]),value(draw['main'][j]),value(why[j]),int(curr['预期进球'][j]),
              value(loss['main'][j] and y[j]==u[j]),value(draw['main'][j] and y[j]==1)]
        z.append(data)
    to_csv(G/'全部合格逐场.csv',h,z)
    to_csv(G/'1.50至1.80专项.csv',h,[v for j,v in enumerate(z) if region[j]])
def run():
    d,opts,flags=restore()
    old=prior7(d)
    rows=[r for r in read(B/'赛前字段.gz') if r['at']>=TEST]
    np.testing.assert_array_equal(d['sid'],[r['sid'] for r in rows])
    goals,y=results(rows)
    result=dict(at=now6(),sha=digest(G/'预测封存.json'),methods=NAMES7,groups={})
    csv=[]
    for name,m in windows(d).items():
        r=result['groups'][name]={}
        for sub,z in subs(d).items():
            f=sub in ('全赔率','专项')
            if name not in ('全部合格','新抽检验') and not f:continue
            q=r[sub]=group_result(d,old,y,opts,m&z,f)
            if not q:continue
            for k,t in q['perf'].items():
                csv.append([name,sub,NAMES7[k],t['n'],t['hit'],t['acc'],t['delta'],t['agreement'],t['selected'],t['hit_draw'],t['precision'],t['recall'],
                    t['lost'],t['pick_opp'],t['hit_opp'],t['precision_opp'],t['recall_opp'],t['auc'],t['auc_draw'],t['logloss'],
                    q.get('loss_alert',{}).get(k,{}).get('hit',''),q.get('draw_alert',{}).get(k,{}).get('hit','')])
            if f:print(name,sub,q['n'],[(k,r0['hit'],r0['hit_opp'],r0['hit_draw']) for k,r0 in q['perf'].items() if k in ('six','main','bold','wide')],flush=True)
    to_csv(G/'各组表现.csv',['范围','分组','方法','场数','首选命中','首选准确率%','较六代净增','低赔一致率%','选平数','命中平局','首平命中率%','平局召回率%',
          '实际低赔方输球','首选对手','命中对手胜','选对手命中率%','输球召回率%','输球AUC','平局AUC','对数损失','专项输球预警命中','专项平局预警命中'],csv)
    full_csv(d,old,y,opts,goals,rows,flags)
    save(G/'检验结果.json',result)
if __name__=='__main__':run()
