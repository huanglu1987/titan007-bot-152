"""固定补充检验范围，复用既有本地报价，其余只读球探公开赛前字段。"""
from pathlib import Path
import sys, hashlib, json, re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
V4=ROOT.parent/'四代模型'
DATA=ROOT/'数据'
WORK=ROOT.parents[1]/'work/v5'
WEIGHT=ROOT/'权重'
sys.path.insert(0,str(V4/'复算'))
import collect as co
from collect import read,write,HISTORY,MARKET,D,BOT,OLD,batch,digest
def save(path,o):
    path.write_text(json.dumps(o,indent=2,ensure_ascii=False,allow_nan=False))
def uid(r):
    return hashlib.sha256(f"v5-noon-oos-20261213|{r['sid']}".encode()).digest()
def plan():
    blocked={r['sid'] for group in ('独立','全域') for r in read(D/(group+'清单.gz'))}
    sources=(MARKET,BOT/'平局专项/新增盘口.jsonl.gz',OLD/'全赛程初盘.jsonl.gz',OLD/'新增初盘.jsonl.gz')
    known={r['sid']:r for src in sources for r in read(src)}
    seen=set(known)|{r['sid'] for r in read(WORK.parent/'bands/selected.gz')}
    for dd in ['draw31/fresh','prices','bands/raw','runtime/odds','t24/raw']:
        for p in (WORK.parent/dd).glob('*.gz'):
            if p.name[:1].isdigit():seen.add(int(re.match('[0-9]+',p.name)[0]))
    frame=[{k:r[k] for k in ['sid','at','lg','league','home','away','neutral','major','page']}
        for r in read(HISTORY) if '2026-10-01 12:00'<=r['at']<'2026-12-11 12:00' and r['sid'] not in blocked]
    assert len(frame)==31551 and len(blocked)==11704
    rows=sorted(frame,key=uid)[:6000]
    assert len(set(r['sid'] for r in rows))==6000
    for r in rows:
        sid=r['sid']
        r['unseen']=sid not in seen
        if sid in known and all(known[sid][k]==r[k] for k in ('at','home','away')):
            old=known[sid]
            for kind in ('eu','ah'):
                fields=('eu','listed_time') if kind=='eu' else ('ah','ou')
                co.dump(sid,kind,{k:old[k] for k in fields if k in old}|dict(sid=sid,at=r['at'],source='prior'))
    write(DATA/'追加抽样.gz',rows)
    record=dict(total=len(frame),excluded=len(blocked),selected=len(rows),fresh=sum(r['unseen'] for r in rows),names=digest(DATA/'追加抽样.gz'),code=digest(Path(__file__)))
    save(ROOT/'抽样锁定.json',record)
    print(record,flush=True)
    return rows
def fetch():
    WORK.mkdir(exist_ok=True,parents=True)
    (WORK/'raw').mkdir(exist_ok=True)
    co.W=WORK
    rows=list(read(DATA/'追加抽样.gz')) if (DATA/'追加抽样.gz').exists() else plan()
    with ThreadPoolExecutor(2) as tp:
        list(tp.map(lambda side:co.fetch(rows,side),['eu','ah']))
def merge():
    import markets
    rows=list(read(DATA/'追加抽样.gz'))
    assert digest(DATA/'追加抽样.gz')==json.loads((ROOT/'抽样锁定.json').read_text())['names']
    for r in rows:
        for kind in ['eu','ah']:
            item=next(read(WORK/'raw'/f"{r['sid']}-{kind}.gz"))
            assert (item['sid'],item['at'])==(r['sid'],r['at'])
            for col in ('eu','snapshot','listed_time','ah','ou','past'):
                if col in item:r[col]=item[col]
            if 'issue' in item:r[kind+'_issue']=item['issue']
            if 'source' in item:r['prior']=True
        if r.get('prior') and 'snapshot' not in r:markets.extra_snapshot(r)
        r.update(markets.trim(r))
        assert 'hg' not in r and 'ag' not in r
    rows.sort(key=lambda r:(r['at'],r['sid']))
    write(DATA/'追加赛前.gz',rows)
    print('追加数据',markets.summary(rows),sum(len(r['eu'])>=5 for r in rows),flush=True)
if __name__=='__main__':
    for arg in sys.argv[1:]:{'fetch':fetch,'merge':merge}[arg]()
