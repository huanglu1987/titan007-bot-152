"""共用赛程和时间约定。正式 BOT 和既有模拟账本只读。"""
from pathlib import Path
import sys
F=Path(__file__).resolve().parents[1]
B=F.parents[1]/'work/v14'
sys.path.insert(0,str(F.parent/'十三代分档预测/复算'))
from common13 import *
import bot11
KEY='281'
COL=CODES.index(KEY)
assert COL==0
TIMES=('临场','午间')
JAN='2026-01-01'
HOLD='2026-10-01'
def now_bj():
    return datetime.now(ZONE).replace(tzinfo=None)
def clock(s):
    return datetime.fromisoformat(str(s)).replace(tzinfo=ZONE).timestamp()
def to_s(t):
    return datetime.fromtimestamp(t,ZONE).strftime('%Y-%m-%d %H:%M')
def valid(book):
    return ((book>1).all(axis=2))
def eligible(book):
    ok=valid(book)
    return ok[:,COL]&(ok[:,1:].sum(1)>=3)
def turnover(entry):
    if not entry:return [0.,0.,0.]
    tm=entry['end']
    tx=[v for v in entry['fills'] if tm-86400<=v[0]<tm and v[3]>=50]
    return [1.,len(tx),sum(v[0]>=tm-7200 for v in tx)]
def load14(timing):
    z=dict(np.load(B/(timing+'.npz'),allow_pickle=False))
    assert not set(z)&{'y','delay','outcome','score','hg','ag','result'}
    return z
def subset(d,select):
    return {k:v[select] for k,v in d.items()}
