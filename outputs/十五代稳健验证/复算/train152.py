from env152 import *
import special152 as special
import risk152 as risk

def seal():
    if (R/'研究锁定.json').exists():
        raise FileExistsError('已锁定，不能覆盖')
    T.mkdir(parents=True,exist_ok=True)
    cfg=dict(A=special.train(),B=risk.train())
    print('开发期',cfg['A']['best'],cfg['B']['best'],flush=True)
    save(R/'模型.json',cfg)
    deps=['模型.json','复算/env152.py','复算/special152.py','复算/risk152.py','复算/train152.py',
          '../十五代修订/封存.json','../十五代修订/改选对照.json','../十五代修订/复算/query151.py',
          '../十五代结构预测/锁定.json','../十四代双模型/复算/returns14.py','../十四代双模型/复算/query14.py']
    save(R/'研究锁定.json',dict(version='15.2',time=datetime.now(ZONE).isoformat(),files={k:digest(R/k) for k in deps},
        first_test=HOLD,embargo=cutoff(HOLD),cash='开发集净收益、去最佳月、去前三及等投入回撤。午间只观察。',
        follow='开发集前推比较12%至18%风险尾部，推理阈值冻结，逐场决定，无当日比例配额。'))
    params()
if __name__=='__main__':
    seal()
