"""新增同季未计分样本。清单只保留无比分元数据。"""
from pathlib import Path
import sys
H=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(H.parent/'七代模型/复算'))
from score7 import *
import prep7, inputs7, flow7
A=H/'数据'
Z=H.parents[1]/'work/v8'
P=H/'权重'
def choose():
    path=A/'新抽赛程.gz'
    if path.exists():
        assert digest(path)==json.loads((H/'新抽锁定.json').read_text())['signature']
        return
    seen={r['sid'] for name in [D/'全域清单.gz',D/'独立清单.gz',DATA/'追加抽样.gz',L/'统一赛前.gz',MARKET, BOT/'平局专项/新增盘口.jsonl.gz',co.OLD/'全赛程初盘.jsonl.gz',co.OLD/'新增初盘.jsonl.gz',B/'新抽赛程.gz'] for r in read(name)}
    for folder in ['draw31/fresh','prices','bands/raw','runtime/odds','t24/raw']:
        seen.update(int(re.match(r'\d+',p.name)[0]) for p in (T.parent/folder).glob('*.gz') if p.name[:1].isdigit())
    pool=[{k:v for k,v in r.items() if k in ('sid','at','lg','home','away','neutral','league','major','page')}
          for r in read(HISTORY) if TEST<=r['at']<OUT and r['sid'] not in seen]
    seq=sorted(pool,key=lambda r:hashlib.sha256(f"20261213-bands8|{r['sid']}".encode()).digest())[:2400]
    assert len(set(r['sid'] for r in seq))==2400 and not set(load7()['sid'])&{r['sid'] for r in seq}
    write(path,seq)
    save(H/'新抽锁定.json',dict(n=len(seq),pool=len(pool),first=TEST,end=OUT,signature=digest(path),at=now6()))
    print('可抽样',len(pool),'新抽',len(seq),flush=True)
def build():
    choose()
    prep7.B=A;prep7.T=Z;prep7.G=H
    prep7.initial()
    inputs7.B=A
    inputs7.extra_inputs()
if __name__=='__main__':build()
