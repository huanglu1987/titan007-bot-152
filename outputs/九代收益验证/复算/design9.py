"""预先固定交易规则、预测截止时刻及比较对象。"""
from sample9 import *
KEY9='281'
ALT9='177'
THRESHOLD=.03
DECIMAL_MAX=8.
LOSS9=.02
NBOOT=20000
CODES={'all':'固定报价商每场取首选','low':'固定报价商每场照选低赔','fair':'只用其他公司临场报价','none':'不加阵容和成交',
        'main':'九代固定公司主规则','no_line':'去掉阵容及核心伤停','no_cash':'去掉成交方向','swap':'更换固定报价商','draw':'只考察模型首选平局'}
def register():
    old,new=plan()
    lock=J/'检验方案.json'
    assert not lock.exists()
    meta=dict(at=now6(),sample=digest(J/'清单锁定.json'),code=digest(Path(__file__)),training_end=prior(START9),
      source='既有市场映射中未用于旧试验的同场比赛，已按比赛号剔除。成交额与最终结果不用于入组。旧训练与留出由时间和比赛号双重隔离。',
      bands=list(PRICE_BANDS),primary=KEY9,alternate=ALT9,cost=LOSS9,minimum=THRESHOLD,max_price=DECIMAL_MAX,
      eligibility='对应午前已有至少5家有效初赔。录入全部首选，缺成交或缺阵容不删除。若午报截止距开球不超过15分钟，首选只基于开盘，临场模拟不参加。',
      hypothesis='比较同一可观察机会下，按固定公司报价排除自身后估值，新增阵容和合约成交信号能否提高折损后的一单位净收益。',
      rules='提前15分钟，以最近60分钟更新且倒数和在1至1.16的参考公司报价筛选，仅在其余公司至少3家可比时模拟。每场最多一项。按模型估计折损后期望最高项选择，门槛3%，赔率最高8。首选与模拟决策分开。报价商固定为Bet 365，Pinnacle只作敏感性检验。赔率商不互相补位。信号锁定后延迟5分钟复核原公司原方向，不重选。',
      stats='主指标为扣除净赢额2%后的信号时点模拟收益率，同时报告5分钟后结果和缺价全亏的压力检验。按午报日重采样20000次，列不确定区间、最大回撤及月度结果。若区间跨零或跨月不稳，不声称稳定盈利。历史回看当场名单不进入本场预测。',
      policies=CODES,new=len(new),old=len(old),research='先前研究影响本轮方法选择。检验集合未使用过这些比赛，但非未来实际成交。前瞻只用实测当时可见的字段。')
    save(lock,meta);print(meta['at'],len(new))
if __name__=='__main__':register()
