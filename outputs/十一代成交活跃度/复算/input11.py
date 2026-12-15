"""前一轮未使用的早期目录。只在采集进程中将十代下载器的读写位置指定到十一代。"""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'十代收益与回撤/复算'))
from source10 import *
import fetch10
DATA=ROOT/'数据'
LAB=ROOT.parents[1]/'work/v11'
EARLY=D10/'early.gz'
PLAN=ROOT/'采集范围.json'
def candidates():
    meta=rd(PLAN)
    assert all(digest(ROOT.parent/name)==val for name,val in meta['files'].items())
    return list(read(EARLY))
def define():
    assert not PLAN.exists()
    full=list(read(EARLY));ids={z['sid'] for z in full}
    old=set(get9('hold')['sid'])|set(get9('train')['sid'])|set(np.load(I/'旧组特征.npz')['sid'])
    for path in (I/'新组.gz',A/'临场成交.gz',D10/'extra.gz'):
        old.update(r['sid'] for r in read(path))
    assert not ids&old and len(full)==len(ids)==len(set(t['eid'] for t in full))
    assert not any(set(t)&{'score','y','hg','ag'} for t in full)
    assert not set(z['eid'] for z in full)&set(z['eid'] for z in read(D10/'extra.gz'))
    files=[EARLY,K/'扩展样本锁定.json',K/'复算/fetch10.py',K/'复算/match10.py',Path(__file__)]
    commit10(PLAN,dict(when=now6(),n=len(full),months=dict(Counter(t['at'][:7] for t in full)),
      text='十代目录中尚未用于九代训练、九代开发与十代扩展的早期场次全部采集。2025年12月仅作历史支持，2026年1至5月按月重拟合，每个训练标签必须比当月早至少32小时。初赔至少5家。赛前15分钟计算并于赛前10分钟复价。',
      files={str(p.relative_to(ROOT.parent)):digest(p) for p in files}))
    print(rd(PLAN)['months'])
if __name__=='__main__':
    if sys.argv[1]=='plan':define()
    else:
        fetch10.X=LAB
        fetch10.D10=DATA
        fetch10.roster=candidates
        {'cash':fetch10.cash,'price':fetch10.price}[sys.argv[1]]()
