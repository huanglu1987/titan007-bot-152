"""先冻结参数和预测，再独立接入赛果联结评分。"""
from forward import *
from model import LABELS
from inputs5 import eligible
CODE=Path(__file__).resolve().parent
GROUPS=['原组','追加']
NAMES['rolling']='五代每周校准'

def files():
    return [*(CODE/n for n in ['sample.py','inputs5.py','transfer.py','model5.py','develop.py','contrast.py','choices.py','protocol.py','forward.py']),
        DATA/'开发输入.npz',DATA/'过往偏差.npz',DATA/'追加抽样.gz',D/'全域参照.gz',D/'独立清单.gz',D/'全域清单.gz',
        V4/'权重/参照31.json',PAST,ROOT/'抽样锁定.json',*sorted(WEIGHT.glob('*.ubj')),WEIGHT/'最终参数.json',
        WEIGHT/'历史学习.json',BOT/'model.json',BOT/'平局专项/policy.py',BOT/'decisions.py',BOT/'signals.py',
        V4/'复算/markets.py',V4/'复算/collect.py',V4/'复算/snapshots.py',HISTORY,MARKET]
def now():
    return datetime.now(ZONE).isoformat(timespec='seconds')
def lock():
    d=load('开发')
    y=d.pop('target')
    assert max(d['at'])<prior('2026-10-01') and np.all(d['n']>=5)
    assert np.array_equal(ground_dev(list(read(DATA/'开发入选.gz'))),y)
    rows=list(read(DATA/'追加抽样.gz'))
    sampling=json.loads((ROOT/'抽样锁定.json').read_text())
    assert digest(DATA/'追加抽样.gz')==sampling['names'] and digest(CODE/'sample.py')==sampling['code']
    assert not set(d['sid']) & set(r['sid'] for r in rows)
    base,allgrid,folds=dev(d,y)
    _,control=compare(d,y)
    res=report(d,y)
    save(ROOT/'开发期.json',{'时间分段':folds,'初始探索':allgrid,'战绩探索':control,'最后方案':res})
    write_grid=[]
    for r in allgrid+control:
        write_grid.append([r.get('scheme','稳健融合加战绩'),r.get('weight',0),r['floor'],r['gap'],r['n'],r['hit'],round(r['acc']*100,4),
             r['picked'],r['drawhit'],round(r['prec']*100,4),round(r['agree']*100,4),*r['periods']])
    to_csv(ROOT/'开发候选.csv',['模型','额外战绩权重','平局概率下限','最大差','场次','首选命中','准确率%','首平','首平命中','首平命中率%','与低赔一致率%','第一期净增','第二期净增','第三期净增'],write_grid)
    models={'noon':train(d,y),'open':train(d,y,False)}
    save(WEIGHT/'最终参数.json',models)
    chosen={'time':now(),'n':len(y),'last':str(max(d['at'])),'periods':folds,
        'criterion':'追加6000场中，正午有至少五家有效欧赔的所有比赛，按场比较五代主方案和3.1的首选。每场恰好一个答案。旧全域样本单独复核，并列两组不重叠合并结果。',
        'primary':'稳健融合，平局概率至少0.305，与最高项差距不超过0.115，并满足平局概率减0.17倍差距至少0.296。若平局本身为最高则直接保留。少于三家可对照报价，回退到3.1。',
        'secondary':'同场列出首平命中率、实际平局召回率与唯一最低初赔一致率。备选只作探索，不能按留出成绩重新指定主方案。每周校准仅用旧全域更早比赛，在该周起点前留出32小时。',
        'inference':'按正午批次配对自助重采样2万次，周区块做敏感性分析。以新增样本为主，合并复核明确包含已见样本。预设目标为全体首选超过60%。',
        'alternatives':dict(NAMES),'hashes':{str(t.relative_to(ROOT.parent)):digest(t) for t in files()}}
    save(ROOT/'模型锁定.json',chosen)
    print('模型已锁定',chosen['time'],len(y),res['primary'])
def verified():
    block=json.loads((ROOT/'模型锁定.json').read_text())
    for file,sha in block['hashes'].items():
        if digest(ROOT.parent/file)!=sha:raise ValueError('锁定后文件发生变化 '+file)
    return json.loads((WEIGHT/'最终参数.json').read_text())
def forecast(d,models):
    p=probabilities(d,models['noon'])['稳健融合']
    p0=probabilities(d,models['open'],False)['稳健融合']
    return strategies(d,p,p0)
def output(group):
    models=verified()
    d=load(group)
    assert 'target' not in d and min(d['n'])>=5 and min(d['at'])>='2026-10-01 12:00' and max(d['at'])<'2026-12-11 12:00'
    assert len(set(d['sid']))==len(d['sid'])
    options=forecast(d,models)
    ref,priorrows=bank()
    if group=='追加':assert not set(d['sid'])&set(ref['sid'])
    options['rolling'],log=refresh(d,ref,priorrows,models['noon'])
    pred={'sid':d['sid']}
    assert set(options)==set(NAMES)
    for key,(p,f) in options.items():
        assert np.allclose(p.sum(1),1.) and np.all(p>0.) and np.all((f>=0)&(f<=2))
        pred['p_'+key]=p
        pred['f_'+key]=f
    np.savez_compressed(DATA/(group+'预测.npz'),**pred)
    v={name:digest(DATA/name) for name in [group+'预测.npz',group+'入选.gz',group+'输入.npz']}
    save(ROOT/(group+'预测锁定.json'),dict(time=now(),model=digest(ROOT/'模型锁定.json'),files=v,rolling=log))
    print(group,'首选已冻结',len(d['sid']),len(log),'个更新时点',flush=True)
def check_group(group):
    lock=json.loads((ROOT/(group+'预测锁定.json')).read_text())
    assert digest(ROOT/'模型锁定.json')==lock['model']
    for name,sha in lock['files'].items():assert digest(DATA/name)==sha
    d=load(group)
    with np.load(DATA/(group+'预测.npz')) as z:
        assert np.array_equal(d['sid'],z['sid'])
        return d,{k:(z['p_'+k],z['f_'+k]) for k in NAMES}
if __name__=='__main__':
    with threadpool_limits(limits=1):
        for arg in sys.argv[1:]:
            if arg=='lock':lock()
            else:output(arg)
