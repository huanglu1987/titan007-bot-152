"""十五代本机研究入口。按北京时间查询，且只写十五代目录。"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from env15 import *
import result15 as outcome
import profit15 as returns
from decisions import choose as dual_mask
from 平局专项.policy import alternatives
from signals import adequate

def load_models():
    record=rd(G/'锁定.json')
    if digest(G/'研究方案.json')!=record['plan']:
        raise ValueError('研究方案与封存不一致')
    rule=rd(G/'研究方案.json')
    for folder,group in [(G/'复算',rule['code']),(O,rule['dependencies'])]:
        for name,h in group.items():
            if digest(folder/name)!=h:
                raise ValueError('依赖已变化，请复核 '+name)
    result={}
    for name,h in record['weights'].items():
        path=WEIGHT/(name+'.json')
        if digest(path)!=h:
            raise ValueError(name+'权重核验失败')
        result[name]=rd(path)
        if result[name]['last']>=cutoff(HOLD):
            raise ValueError('训练越过隔离期')
    return result

def clean(src):
    rows=old.clean(src)
    source={v['sid']:v for v in src}
    for r in rows:
        r['ah']=source[r['sid']].get('ah',{})
        if r['at']<HOLD:
            raise ValueError('只支持2026年10月起的比赛')
        if not r.get('eu_fetched') or old.captured(r)>=clock(r['at']):
            raise ValueError('不能核实为赛前欧赔')
    return rows

def side(rows,x,op,w):
    out=[dict(timing='',status='不在观察时段',direction='',price='',peers='',score=['']*3,est=['']*3)
         for r in rows]
    tags=np.array([old.window(r) for r in rows])
    for tag in TIMES:
        ix=np.flatnonzero(tags==tag)
        if not len(ix):
            continue
        d=old.snapshot([rows[i] for i in ix],x[ix],op[ix],tag)
        pred=returns.apply(d,w[tag])
        raw,pick=cash.allocate(d,pred['score'],cash.SIGNAL_HURDLE,tag)
        can=eligible(d['quotes'])
        for j,i in enumerate(ix):
            v=out[i]
            v.update(timing=tag,peers=int(valid(d['quotes'][j:j+1,1:]).sum()),
                     status='缺同期报价' if not can[j] else '未过门槛' if raw[j]<0
                     else '批内限额跳过' if pick[j]<0 else '模拟候选')
            if can[j]:
                v.update(score=pred['score'][j].tolist(),est=pred['est'][j].tolist())
            if pick[j]>=0:
                v.update(direction=LABELS[pick[j]],price=float(d['quotes'][j,0,pick[j]]))
    return out

def run(rows,x,w):
    if not rows:
        return []
    if x.shape!=(len(rows),59) or not np.isfinite(x).all():
        raise ValueError('球队历史字段不全')
    p,ref,_=bot12.from_matrix(x)
    op=old.matrix(rows)
    result=outcome.infer(p,op,w['赛果'])
    prob,first=result['prob'],result['first']
    try:
        b=side(rows,x,op,w)
    except (ValueError,TypeError,KeyError,AssertionError,OSError) as exc:
        print('机会估计失败，保留赛果',type(exc).__name__,file=sys.stderr)
        b=[dict(timing='',status='机会模型不可用',direction='',price='',peers='',score=['']*3,est=['']*3) for r in rows]
    policy=rd(P/'model.json')['policy']
    dual=dual_mask(rows,prob,policy)
    second,score=alternatives(prob,first,np.array([adequate(r) for r in rows]),dual,policy['draw'])
    selected=np.lexsort(([r['sid'] for r in rows],-score))[:int(dual.sum())]
    if (score[selected]<0).any():
        raise ValueError('双选不合格')
    use=set(selected.tolist())
    output=[]
    for i,r in enumerate(rows):
        j=first[i]
        fav=result['f'][i]
        output.append(dict(sid=r['sid'],at=r['at'],league=r['league'],home=r['home'],away=r['away'],
            n=len(r['eu']),captured=r['eu_fetched'],version='15.0',prob=prob[i].tolist(),base=p[i].tolist(),
            first=LABELS[j],second=LABELS[second[i]] if i in use else '',ref=LABELS[ref[i]],
            top=LABELS[prob[i].argmax()],low=float(result['low'][i]),fav=LABELS[fav] if result['unique'][i] else '并列',
            R=float(result['R'][i]),loss=float(result['heads'][i,2]) if result['team'][i] else '',
            high=bool(result['high'][i]),opportunity=b[i]))
    return output

def export(rows,path,usage):
    head=['用途','比赛ID','开球时间','赛事','主队','客队','有效公司数','报价采集时间','版本',
          '主胜概率','平局概率','客胜概率','概率最高项','首选','次选','十四代首选','最低平均初赔','最低项',
          '相对平赔R','低赔方直接失利专项概率','专项档','机会时点','参考公司数','机会判断','模拟方向','计价',
          '主胜模拟净收益估计','平局模拟净收益估计','客胜模拟净收益估计','主胜折后','平局折后','客胜折后']
    def values():
        for r in rows:
            v=r['opportunity']
            yield [usage,r['sid'],r['at'],r['league'],r['home'],r['away'],r['n'],r['captured'],r['version'],
                 *predict.percentages(r['prob']),r['top'],r['first'],r['second'],r['ref'],round(r['low'],4),
                 r['fav'],round(r['R'],4),r['loss'],'≥2.40' if r['high'] else '常规',v['timing'],
                 v['peers'],v['status'],v['direction'],v['price'],*v['est'],*v['score']]
    writecsv(path,head,values())

def query(when,league=''):
    weights=load_models()
    predict.CACHE=C/'查询缓存'
    start,end=predict.parse_query(when)
    fixtures,issues,excluded=predict.fixtures(start,end,league,refresh=True)
    print('赛程',len(fixtures),'场，排除',dict(excluded),flush=True)
    if not fixtures:
        print('无可核实未开赛比赛',issues)
        return
    hist,extra=predict.history_at(fixtures,rd(P/'model.json')['meta']['last_page'],predict.now())
    issues.extend(extra)
    near=[r for r in fixtures if 600<clock(r['at'])-datetime.now(ZONE).timestamp()<=1200]
    if near:
        money,extra=bot11.activity(near)
        issues.extend(extra)
        for r in near:
            if r['sid'] in money:
                r['money']=money[r['sid']]
    predict.fill_prices(fixtures,refresh=True)
    current=predict.now().strftime(predict.FMT)
    active=[r for r in fixtures if r['at']>current and r.get('eu_fetched') and not r['price_late']]
    rows=clean(active)
    late=sum(r['at']<=current or r['price_late'] for r in fixtures)
    failed=len(fixtures)-len(active)-late
    print('合格',len(rows),'恰好5家',sum(len(r['eu'])==5 for r in rows),
          '不足5家',len(active)-len(rows),'开赛或超时',late,'未取到',failed,'异常',issues,flush=True)
    if not rows:
        return
    x=bot12.matrix(hist,rows)
    result=run(rows,x,weights)
    now=predict.now()
    take=[i for i,v in enumerate(result) if v['at']>now.strftime(predict.FMT)]
    if not take:
        print('生成时已开赛，跳过全部')
        return
    if len(take)!=len(rows):
        print('生成时已开赛，另跳过',len(rows)-len(take),'场')
    result=[result[i] for i in take]
    path=G/'赛前查询'/now.strftime('%Y%m%d-%H%M%S-%f')
    path.mkdir(parents=True,exist_ok=False)
    export(result,path/'预测.csv','十五代本机赛前研究')
    save(path/'预测.json',result)
    np.savez_compressed(path/'赛前.npz',x=x[take],opening=old.matrix(rows)[take],
                         sid=np.array([r['sid'] for r in result]))
    save(path/'封存.json',dict(when=now.replace(tzinfo=ZONE).isoformat(),version='15.0',
           lock=digest(G/'锁定.json'),issues=issues,files={v.name:digest(v) for v in path.iterdir()}))
    for r in result:
        print(r['at'],r['league'],r['home'],r['away'],r['first'],r['second'] or '—',
              *predict.percentages(r['prob']),r['opportunity']['status'])
    print(path/'预测.csv')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description='十五代候选模型，仅本机查询，无推送')
    parser.add_argument('window')
    parser.add_argument('--league',default='')
    args=parser.parse_args()
    query(args.window,args.league)
