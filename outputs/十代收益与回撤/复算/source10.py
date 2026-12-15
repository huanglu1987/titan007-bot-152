"""定时截断的球探初赔和临场价，按同比赛号配对公开合约。目录和样本不输出比分。"""
import sys
from pathlib import Path
K=Path(__file__).resolve().parents[1]
X=K.parents[1]/'work/v10'
D10=K/'数据'
sys.path.insert(0,str(K.parent/'九代收益验证/复算'))
from trade9 import *
import csv
from judge import to_csv
def rd(p):return json.loads(p.read_text())
def commit10(p,x):
    tmp=p.with_suffix(p.suffix+'.part')
    save(tmp,x);tmp.replace(p)
def gz(p,x):
    tmp=p.with_name(p.stem+'.part.gz')
    write(tmp,x);tmp.replace(p)
def catalog10():
    # 每周分段，留出与原资料的重合时间便于市场去重
    left=datetime(2025,12,1,tzinfo=ZONE);right=datetime(2026,8,3,tzinfo=ZONE)
    dates=[left+timedelta(days=d) for d in range(0,(right-left).days,7)][::-1]
    def one(t):
        p=X/'market'/f'{t:%Y%m%d}.gz'
        if p.is_file():return list(read(p))
        v=flow7.catalog(t,min(t+timedelta(days=7),right),True,.35)
        gz(p,v);return v
    allrows={}
    with ThreadPoolExecutor(3) as ex:
        for t,rows in zip(dates,ex.map(one,dates)):
            print(t.date(),len(rows),len(allrows),flush=True)
            for r in rows:
                assert allrows.setdefault(r['slug'],r)==r
    gz(D10/'此前目录.gz',sorted(allrows.values(),key=lambda v:(v['at'],v['slug'])))
if __name__=='__main__' and 'market' in sys.argv:catalog10()

def fixtures10():
    fp=D10/'球探无比分赛程.gz'
    if not fp.exists():
        raw={}
        for f in [HISTORY,L/'末两日清单.gz']:
            for a in read(f):
                if not '2025-12-01'<=a['at']<END9 or (f==HISTORY and a['at']>=OUT):continue
                v={k:a[k] for k in ['sid','at','lg','league','home','away']}
                assert raw.setdefault(v['sid'],v)==v
        gz(fp,raw.values())
    return list(read(fp))
if __name__=='__main__' and 'base' in sys.argv:print(len(fixtures10()))
