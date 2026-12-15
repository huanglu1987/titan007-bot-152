"""独立本机查询，保留原十五代。模拟结果不写正式账本。"""
from env151 import *
import outcome151 as a
import guard151
import risk151 as b
from decisions import choose as dual_mask
from signals import adequate
from 平局专项.policy import alternatives
import argparse

def estimate(p,x,opening,models,cfg,guard):
    res=a.infer(p,opening,x,cfg['A'],models['赛果'])
    z=base.design(p,opening)
    res['limited']=guard151.select(z,res['prob'],cfg['A']['choice'],guard)
    res['orig']=base.infer(p,opening,models['赛果'])['first']
    res['ref']=bot12.first(p)
    return res

def market(rows,x,op,models,cfg):
    tags=np.array([old.window(r) for r in rows])
    blank=lambda status:dict(tag='',status=status,side='',price='',score='',count=0)
    values=[blank('不在观察时段') for r in rows]
    for tag in TIMES:
        ix=np.flatnonzero(tags==tag)
        if not len(ix):
            continue
        g=[rows[i] for i in ix]
        d=old.snapshot(g,x[ix],op[ix],tag)
        model=cfg[tag]
        est=income.apply(d,models[tag])
        trial=b.pick(d,est,tag,model['mode'],model['limit'])
        ok=eligible(d['quotes'])
        for j,i in enumerate(ix):
            sel=trial['pick'][j]
            status='缺同期报价' if not ok[j] else '未过门槛' if trial['raw'][j]<0 else '批内限额跳过' if sel<0 else '仅模拟观察'
            rec=blank(status)
            rec.update(tag=tag,count=int(valid(d['quotes'][j:j+1,1:]).sum()))
            if sel>=0:
                rec.update(side=LABELS[sel],price=float(d['quotes'][j,0,sel]),score=float(trial['score'][j,sel]))
            values[i]=rec
    return values

def run(rows,x,cfg,models,guard):
    if not rows:
        return []
    if x.shape!=(len(rows),59) or not np.isfinite(x).all():
        raise ValueError('战绩特征错误')
    op=old.matrix(rows)
    p=bot12.from_matrix(x)[0]
    res=estimate(p,x,op,models,cfg,guard)
    prob,sel=res['prob'],res['limited']
    try:
        side=market(rows,x,op,models,cfg)
    except (ValueError,OSError,KeyError,TypeError,AssertionError) as error:
        print('缺少合规机会输入',type(error).__name__,file=sys.stderr)
        side=[dict(status='机会估计异常',tag='',count=0,side='',price='',score='') for _ in rows]
    rule=rd(P/'model.json')['policy']
    mask=dual_mask(rows,prob,rule)
    second,scores=alternatives(prob,sel,np.array([adequate(r) for r in rows]),mask,rule['draw'])
    choices=np.lexsort(([r['sid'] for r in rows],-scores))[:int(mask.sum())]
    assert (scores[choices]>=0).all()
    chosen=set(choices)
    result=[]
    for i,r in enumerate(rows):
        result.append(dict(sid=r['sid'],at=r['at'],league=r['league'],home=r['home'],away=r['away'],
            n=len(r['eu']),captured=r['eu_fetched'],version='15.1限幅',prob=prob[i].tolist(),
            top=LABELS[prob[i].argmax()],first=LABELS[sel[i]],second=LABELS[second[i]] if i in chosen else '',
            conservative=LABELS[res['first'][i]],original=LABELS[res['orig'][i]],ref=LABELS[res['ref'][i]],
            low=float(res['low'][i]),fav=LABELS[res['f'][i]] if res['unique'][i] else '并列',
            risk=float(res['heads'][i,2]) if res['team'][i] else '',opportunity=side[i]))
    return result

def export(records,path,mode):
    head=['用途','比赛ID','开球时间','赛事','主队','客队','公司数','抓取','版本','主胜','平局','客胜',
          '概率最高项','限幅首选','次选','分档版首选','十五代','十四代','最低平均初赔','最低项','低赔方直接输专项概率',
          '观察时点','参考公司数','模型状态','模拟方向','报价','折后值']
    def line(r):
        v=r['opportunity']
        return [mode,*[r[k] for k in ['sid','at','league','home','away','n','captured','version']],
              *predict.percentages(r['prob']),r['top'],r['first'],r['second'],r['conservative'],r['original'],r['ref'],
              r['low'],r['fav'],r['risk'],v['tag'],v['count'],v['status'],v['side'],v['price'],v['score']]
    writecsv(path,head,map(line,records))

def query(when,league=''):
    cfg=load151()
    models=prev.load_models()
    rule=guard151.guard()
    predict.CACHE=TEMP/'查询缓存'
    start,stop=predict.parse_query(when)
    fixtures,issues,excluded=predict.fixtures(start,stop,league,refresh=True)
    print('查询范围内赛程',len(fixtures),'另排除',dict(excluded),flush=True)
    if not fixtures:
        print('没有可确认的未开赛比赛',issues)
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
    selected=[]
    skip=[]
    for r in fixtures:
        reason=''
        if r['at']<=predict.now().strftime(predict.FMT) or r.get('price_late'):
            reason='已开赛或超时'
        elif not r.get('eu_fetched'):
            reason='欧赔未取到'
        elif not prev.clean([r]):
            reason='初赔不足5家'
        if reason:
            skip.append([r['sid'],r['at'],r['home'],r['away'],reason,' '.join(r.get('notes',[]))[:150]])
        else:
            selected.append(r)
    rows=prev.clean(selected)
    print('满足门槛',len(rows),'跳过',dict(Counter(k[4] for k in skip)),issues,flush=True)
    if not rows:
        return
    x=bot12.matrix(hist,rows)
    result=run(rows,x,cfg,models,rule)
    now=predict.now()
    keep=np.array([r['at']>now.strftime(predict.FMT) for r in result])
    skip.extend([[r['sid'],r['at'],r['home'],r['away'],'生成时开赛',''] for r,u in zip(result,keep) if not u])
    result=[r for r,u in zip(result,keep) if u]
    if not result:
        print('已到开球时间，全部跳过')
        return
    path=ROOT/'赛前查询'/now.strftime('%Y%m%d-%H%M%S-%f')
    path.mkdir(parents=True,exist_ok=False)
    export(result,path/'预测.csv','15.1本机赛前验证')
    writecsv(path/'未入选.csv',['比赛ID','开球','主队','客队','原因','备注'],skip)
    save(path/'预测.json',result)
    save(path/'输入.json',[r for r,u in zip(rows,keep) if u])
    np.savez_compressed(path/'战绩.npz',x=x[keep],sid=[r['sid'] for r in result])
    save(path/'封存.json',dict(when=now.replace(tzinfo=ZONE).isoformat(),version='15.1限幅',
         window=when,total=len(fixtures),qualified=len(result),skipped=len(skip),excluded=dict(excluded),issues=issues,
         source=digest(ROOT/'封存.json'),guard=digest(ROOT/'改选对照.json'),query=digest(Path(__file__)),
         files={f.name:digest(f) for f in path.iterdir()}))
    for r in result:
        print(r['at'],r['league'],r['home'],r['away'],r['first'],r['second'] or '—',
              *predict.percentages(r['prob']),r['opportunity']['status'])
    print(path/'预测.csv')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description='15.1 本机研究，不会推送或交易')
    parser.add_argument('window')
    parser.add_argument('--league',default='')
    args=parser.parse_args()
    query(args.window,args.league)
