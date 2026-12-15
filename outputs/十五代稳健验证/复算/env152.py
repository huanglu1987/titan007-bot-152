"""15.2 只读引用此前的模型、数据与计价约定。"""
from pathlib import Path
import sys
R=Path(__file__).resolve().parents[1]
T=R.parents[1]/'work/v152'
sys.path.insert(0,str(R.parent/'十五代修订/复算'))
from env151 import *
import query151 as q
import guard151 as guard
import outcome151 as a
import risk151 as b
from score151 import locked, MONTHS

def params():
    load151()
    guard.guard()
    manifest=rd(R/'研究锁定.json')
    for p,h in manifest['files'].items():
        if digest(R/p)!=h:
            raise ValueError('研究参数或依赖校验失败 '+p)
    return rd(R/'模型.json')
