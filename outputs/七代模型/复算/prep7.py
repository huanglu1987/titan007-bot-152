"""从同一完场表选择六代检验以外的比赛。先冻结无比分候选清单。"""
import sys
from pathlib import Path
G=Path(__file__).resolve().parents[1]
T=G.parents[1]/'work/v7'
B=G/'数据'
K7=G/'权重'
sys.path.insert(0,str(G.parent/'六代模型/复算'))
from plan6 import *
import gather6
from gather6 import MAJOR,SECOND,WIDE
def random_dates():
    excepted={r['sid'] for name in [D/'全域清单.gz',D/'独立清单.gz',DATA/'追加抽样.gz',L/'统一赛前.gz',MARKET, BOT/'平局专项/新增盘口.jsonl.gz',co.OLD/'全赛程初盘.jsonl.gz',co.OLD/'新增初盘.jsonl.gz'] for r in read(name)}
    for folder in ['draw31/fresh','prices','bands/raw','runtime/odds','t24/raw']:
        excepted.update(int(re.match(r'\d+',p.name)[0]) for p in (T.parent/folder).glob('*.gz') if p.name[:1].isdigit())
    pool=[{k:v for k,v in r.items() if k in ('sid','at','lg','home','away','neutral','league','major','page')}
          for r in read(HISTORY) if TEST<=r['at']<OUT and r['sid'] not in excepted]
    ordered=sorted(pool,key=lambda r:hashlib.sha256(f"20261213-first7|{r['sid']}".encode()).digest())
    seq=ordered[:2400]
    assert len(set(r['sid'] for r in seq))==2400
    write(B/'新抽赛程.gz',seq)
    save(G/'新抽锁定.json',dict(n=len(seq),pool=len(pool),first=TEST,end=OUT,signature=digest(B/'新抽赛程.gz'),at=now6()))
    print('可抽样',len(pool),'新抽',len(seq),flush=True)
    return seq
def select():
    seq=list(read(B/'新抽赛程.gz'))
    assert json.loads((G/'新抽锁定.json').read_text())['signature']==digest(B/'新抽赛程.gz')
    return seq
def initial():
    seq=select() if (B/'新抽赛程.gz').exists() else random_dates()
    co.W=T
    with ThreadPoolExecutor(2) as ex:list(ex.map(lambda k:co.fetch(seq,k),('eu','ah')))
    rows=[]
    for r in seq:
        for k in ('eu','ah'):
            v=next(read(T/'raw'/f"{r['sid']}-{k}.gz"))
            assert v['sid']==r['sid'] and v['at']==r['at']
            r.update({a:v[a] for a in ('eu','ah','ou','snapshot','listed_time','past') if a in v})
            if 'issue' in v:r[k+'_issue']=v['issue']
        rows.append(trim(r))
    rows.sort(key=lambda r:(r['at'],r['sid']))
    write(B/'抽样全表.gz',rows)
    kept=eligible(rows)
    assert not set(r['sid'] for r in kept)&set(load6()['sid'])
    write(B/'新抽入选.gz',kept)
    print('合格',len(kept),Counter(r.get('eu_issue','ok') for r in rows),flush=True)
def squad_extra():
    # 优先扩大有此前技术统计但尚无阵容数据的赛事，覆盖六代之前未收集的中小联赛。
    s=list(read(L/'技术日程.gz'))
    cache={r['sid'] for r in read(L/'阵容日程.gz')}
    s=[r for r in s if r['sid'] not in cache and r['at']>='2026-08-23']
    s.sort(key=lambda r:(r['at'],r['sid']))
    print('补阵容',len(s),Counter(r['lg'] for r in s),flush=True)
    gather6.U=T;gather6.L=B
    gather6.fetch(s,'line')
if __name__=='__main__':
    {'extra':squad_extra,'sample':initial}[sys.argv[1]]()
