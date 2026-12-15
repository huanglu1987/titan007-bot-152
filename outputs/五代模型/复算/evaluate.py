"""逐场联结赛果。给两组同场、可复核的主指标和按午报批次配对的区间。"""
from protocol import *
from guard import extend
NAMES=dict(NAMES,guard='按亚盘家数保留平局判断')
NAMES['high']='五代收紧首平'
NAMES['dual']='五代多信号首平'
from scipy.stats import binomtest
from odds_bands import describe,PRICE_BANDS,DIST_BANDS
import math, csv
from datetime import date
def count(m):return int(np.sum(m))
def pct(a,b):return round(float(a)*100./b,6) if b else None
def truth(records):
    by_id={r['sid']:r for r in records}
    assert len(by_id)==len(records)
    g={}
    for r in read(HISTORY):
        v=by_id.get(r['sid'])
        if v:
            assert all(v[k]==r[k] for k in ['at','lg','home','away'])
            assert r['sid'] not in g
            g[r['sid']]=[r['hg'],r['ag']]
    assert len(g)==len(records)
    goals=np.array([g[r['sid']] for r in records])
    assert (goals>=0).all()
    return goals,(1+np.sign(goals[:,1]-goals[:,0])).astype(int)
def stats(y,fav,p,f,base):
    n=len(y)
    ok=f==y;ref=base==y
    valid=fav>=0
    dual=valid&(fav!=f)
    pos=f==1
    actual=y==1
    pickhit=count(pos&actual)
    correct=count(ok)
    ix=np.arange(n)
    ll=-np.log(p[ix,y]).mean()
    return dict(n=n,hit=correct,acc=pct(correct,n),changed=count(f!=base),gain=count(ok&~ref),loss=count(~ok&ref),
        delta=correct-count(ref),diff=pct(correct-count(ref),n),selected=count(pos),draws=count(actual),hit_draw=pickhit,
        precision=pct(pickhit,count(pos)),recall=pct(pickhit,count(actual)),share=pct(count(pos),n),
        valid=count(valid),align=count(valid&(f==fav)),agreement=pct(count(valid&(f==fav)),count(valid)),
        against=count(dual),against_ok=count(ok&dual),against_low=count((fav==y)&dual),against_net=count(ok&dual)-count((fav==y)&dual),
        drawgain=count(ok&~ref&pos),drawloss=count(ref&~ok&(base==1)),other_net=count(ok&~pos)-count(ref&(base!=1)),
        logloss=round(float(ll),7),brier=round(float(np.square(p-np.eye(3)[y]).sum(1).mean()),7),
        near60=int(max(0,math.floor(.6*n)+1-correct)),highest=count(f!=p.argmax(1)))
def intervals(days,y,low,base,new,weekly=False,n=20000):
    if weekly:days=(days.astype('datetime64[D]')-np.datetime64('2026-10-01')).astype(int)//7
    days,ix=np.unique(days,return_inverse=True)
    draw=y==1;valid=low>=0
    cols=[np.ones(len(y)),draw,valid]
    for pred in (base,new):cols.extend([pred==y,(pred==1)&draw,pred==1,(pred==low)&valid])
    mat=np.column_stack([np.bincount(ix,weights=x) for x in cols])
    rng=np.random.default_rng(261213)
    counts=rng.multinomial(len(days),np.full(len(days),1/len(days)),n)
    total,actual,v,bok,bd,bsel,ba,nok,nd,nsel,na=(counts@mat).T
    def safe(a,b):return np.divide(a,b,out=np.full_like(a,np.nan),where=(b>0))
    def q(a):return np.round(np.nanquantile(a,[.025,.975])*100,4).tolist()
    return dict(units=len(days),new=q(nok/total),acc=q((nok-bok)/total),
        recall=q(safe(nd-bd,actual)),precision=q(safe(nd,nsel)-safe(bd,bsel)),agreement=q(safe(na-ba,v)))
def table(d,y,out,mask,keys=None):
    ix=np.flatnonzero(mask)
    return {key:stats(y[ix],d['fav'][ix],out[key][0][ix],out[key][1][ix],out['base'][1][ix]) for key in (keys or NAMES)}
def pair(d,y,out):
    base=out['base'][1];new=out['primary'][1]
    values=table(d,y,out,np.ones(len(y),bool))
    r=values['primary']
    stats0=values['base']
    assert r['delta']==r['gain']-r['loss']==r['hit_draw']-stats0['hit_draw']+r['other_net']
    masks={'恰好5家':d['n']==5,'至少6家':d['n']>=6,'无亚盘':d['count']==0,'亚盘1至2家':(d['count']>=1)&(d['count']<=2),
      '亚盘至少3家':d['count']>=3,'午前明细至少3家':d['observed']>0,'明细不足3家':d['observed']==0,'有午前变赔':d['moves']>0,
      '最低项唯一':d['fav']>=0,'主方案改变首选':base!=new,'主方案改为首平':(base!=1)&(new==1),'主方案取消首平':(base==1)&(new!=1),
      '主方案主客互换':(base!=1)&(new!=1)&(base!=new)}
    for month in ('10','11','12'):masks[month+'月']=np.char.startswith(d['days'],'2026-'+month)
    bands=np.array([describe(a)[-2:] for a in d['prices']])
    for v in PRICE_BANDS:masks['最低初赔 '+v]=bands[:,0]==v
    for v in DIST_BANDS:masks['次低差 '+v]=bands[:,1]==v
    masks['主方案所选概率≥60%（仅诊断）']=out['primary'][0][np.arange(len(y)),new]>=.60
    parts={k:table(d,y,out,m,['base','primary','dual','guard']) for k,m in masks.items() if m.any()}
    hist={}
    for x in PRICE_BANDS:
        for z in DIST_BANDS:
            m=(bands[:,0]==x)&(bands[:,1]==z)
            if m.any():hist[x+' / '+z]=table(d,y,out,m,['base','primary','dual','guard'])
    day,week=[intervals(d['days'],y,d['fav'],base,new,w) for w in [False,True]]
    test=binomtest(r['gain'],r['gain']+r['loss']).pvalue if r['gain']+r['loss'] else 1.
    extra=out['dual'][1]
    day2,week2=[intervals(d['days'],y,d['fav'],base,extra,w) for w in [False,True]]
    reg=values['dual']
    assert reg['delta']==reg['gain']-reg['loss']==reg['hit_draw']-stats0['hit_draw']+reg['other_net']
    test2=binomtest(reg['gain'],reg['gain']+reg['loss']).pvalue if reg['gain']+reg['loss'] else 1.
    third=out['guard'][1]
    day3,week3=[intervals(d['days'],y,d['fav'],base,third,w) for w in [False,True]]
    # 事后上界只用来解释还缺多少场，不参与选型或宣称为模型准确率。
    possible=int(np.any([out[k][1]==y for k in ('base','primary','dual','guard')],axis=0).sum())
    return dict(guard_day=day3,guard_week=week3,oracle=dict(hit=possible,acc=pct(possible,len(y))),all=values,details=parts,grid=hist,day=day,week=week,paired_p=float(test),dual_day=day2,dual_week=week2,dual_p=float(test2),distinct=len(set(d['sid'])))
def label(n):
    return LABELS[n] if n>=0 else '并列'
def details(groups,records,d,g,y,out,filename='全部逐场.csv'):
    keys=['样本','比赛号','开球时间','午报批次','赛事','主队','客队','欧赔家数','亚盘家数','同公司午前明细','午前变赔家数','最低初赔项','最低初赔','次低减最低',
        '低赔分档','差距分档','3.1首选','五代主方案首选','五代主胜概率','五代平局概率','五代客胜概率','五代概率最高项','主方案首选说明','主方案与低赔','比分','赛果','3.1首选命中','主方案命中','主方案净增','多信号首平方案','多信号命中','多信号净增','补充首选','补充命中','补充净增','3.1主胜概率','3.1平局概率','3.1客胜概率','补充主胜概率','补充平局概率','补充客胜概率']
    rest=[v for v in NAMES if v not in ['base','primary','dual','guard']]
    keys.extend([NAMES[k]+'首选' for k in rest]+['完场页','欧赔页','分析页'])
    a=out['base'][1];p,b=out['primary']
    def walk():
        for i,r in enumerate(records):
            sid=r['sid']
            assert sid==d['sid'][i] and len(r['eu'])==d['n'][i]>=5
            low,_,_,gap,l1,l2=describe(d['prices'][i])
            q=p[i].argmax()
            u,v=map(int,g[i])
            why='沿用3.1' if d['observed'][i]==0 else ('平局概率最高' if q==1 else '平局优先') if b[i]==1 else ''
            follows='并列' if d['fav'][i]<0 else '一致' if b[i]==d['fav'][i] else '不同'
            yield [groups[i],sid,r['at'],r['batch'],r['league'],r['home'],r['away'],len(r['eu']),len(r['ah']),
              len(r.get('snapshot',{})),round(d['moves'][i]*d['n'][i]),label(d['fav'][i]),low,gap,l1,l2,
              label(a[i]),label(b[i]),*np.round(p[i],8),label(q),why,follows,f'{u}-{v}',label(y[i]),int(a[i]==y[i]),int(b[i]==y[i]),
              int(b[i]==y[i])-int(a[i]==y[i]),label(out['dual'][1][i]),int(out['dual'][1][i]==y[i]),int(out['dual'][1][i]==y[i])-int(a[i]==y[i]),label(out['guard'][1][i]),int(out['guard'][1][i]==y[i]),int(out['guard'][1][i]==y[i])-int(a[i]==y[i]),
              *np.round(out['base'][0][i],8),*np.round(out['guard'][0][i],8),*[label(out[k][1][i]) for k in rest],
              'https://bf.titan007.com/football/Over_'+r['page'].replace('-','')+'.htm',f'https://1x2.titan007.com/oddslist/{sid}.htm',
              f'https://m.titan007.com/Analy/Analysis/{sid}.htm']
    to_csv(ROOT/filename,keys,walk())
def export(analysis):
    kv=['n','hit','acc','gain','loss','delta','diff','selected','hit_draw','precision','draws','recall','valid','align','agreement','against','against_ok','against_low','against_net','logloss','brier']
    h=['样本','分层','方案','场次','首选命中','首选准确率%','改对','改错','净增','差值_百分点','首选平局','首平命中','首平命中率%','实际平局','平局召回率%','唯一低赔场数','低赔一致','一致率%','非低赔','非低赔命中','同场低赔命中','相比低赔净增','对数损失','布里尔分数']
    def lines():
        for name,data in analysis.items():
            for zone,ms in [('所有入选',data['all']),*data['details'].items(),*data['grid'].items()]:
                for k,r in ms.items():yield [name,zone,NAMES[k],*[r[x] for x in kv]]
    to_csv(ROOT/'方案与分档.csv',h,lines())
def run():
    verified()
    both=[extend(k) for k in GROUPS]
    records=[list(read(DATA/(k+'入选.gz'))) for k in GROUPS]
    rows=[r for ss in records for r in ss]
    groups=np.array([k for k,part in zip(GROUPS,records) for r in part])
    d={k:np.concatenate([z[0][k] for z in both]) for k in both[0][0]}
    out={k:tuple(np.concatenate([z[1][k][i] for z in both]) for i in (0,1)) for k in NAMES}
    assert np.array_equal(d['sid'],[r['sid'] for r in rows])
    assert min(d['n'])>=5 and not set(load('开发')['sid'])&set(d['sid'])
    goals,y=truth(rows)
    subset={'追加':groups=='追加','原组':groups=='原组','合并':np.ones(len(y),bool),'新采':(groups=='追加')&d['unseen']}
    result={}
    for k,m in subset.items():
        dd=cut(d,m)
        result[k]=pair(dd,y[m],{key:(p[m],f[m]) for key,(p,f) in out.items()})
        b=result[k]['all']['base'];r=result[k]['all']['primary']
        print(k,*[(m['n'],m['hit'],m['acc'],m['agreement'],m['selected'],m['hit_draw'],m['precision'],m['recall']) for m in (b,r)],result[k]['day'],flush=True)
    assert result['原组']['all']['base']['hit']==3063 and result['原组']['all']['base']['n']==5631
    details(groups,rows,d,goals,y,out)
    sd,so=extend('存档')
    sr=list(read(DATA/'存档入选.gz'))
    archive=json.loads((ROOT/'存档检验约定.json').read_text())
    assert sorted(sd['sid'].tolist())==archive['ids'] and not set(sd['sid'])&set(d['sid'])
    sg,sy=truth(sr)
    result['存档']=pair(sd,sy,so)
    details(np.full(len(sr),'存档'),sr,sd,sg,sy,so,'存档逐场.csv')
    export(result)
    extra=list(read(DATA/'追加赛前.gz'))
    audit=dict(clock=now(),sample=len(extra),new=sum(r['unseen'] for r in extra),valid=len(records[1]),
        missing=count([bool(r.get('eu_issue')) for r in extra]),issues=dict(Counter(r['eu_issue'] for r in extra if 'eu_issue' in r)),
        asian_issues=dict(Counter(r['ah_issue'] for r in extra if 'ah_issue' in r)),snapshots=count(d['observed']>0),updates=count(d['moves']>0))
    save(ROOT/'回测结果.json',dict(scores=result,labels=dict(NAMES),flow=audit))
    print(audit,flush=True)
if __name__=='__main__':run()
