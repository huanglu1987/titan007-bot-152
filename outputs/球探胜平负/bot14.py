"""十四代正式入口。赛果、机会判断分别计算，报价缺失时保留赛果。"""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

import bot12
from model import LABELS

VERSION = "14.0"
ROOT = Path(__file__).resolve().parents[1] / "十四代双模型"
INFO = ("十四代双模型。赛果沿用十二代。机会模型独立评估三个方向，可以跳过整场。"
        "模拟候选不计入首选或次选，历史检验未证实稳定盈利。")
RULE = ("午间取对应午报日 11:55 至 12:00 的快照，临场取开球前 10 至 20 分钟的快照。"
        "Bet 365 和至少三家其他公司均须有一小时内的有效报价。"
        "每个时点按午报日、同一批次最多 3 场，同一赛事最多 1 场。重复手动查询不跨批累计。")
COLUMNS = ["赛果模型版本", "机会模型时点", "机会报价采集时间", "机会参考公司数", "机会达标成交笔数",
           "机会判断", "模拟方向", "模拟报价", "模拟方向与首选",
           *[f"机会{side}净收益估计" for side in LABELS], *[f"机会{side}折后分数" for side in LABELS]]


def engine():
    # 研究入口也会导入 predict，延迟加载可避免循环初始化。
    folder = str(ROOT / "复算")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import query14
    if query14.F != ROOT:
        raise ValueError("十四代程序路径不符")
    return query14


def annotate(rows, policy):
    if any(r.get("outcome_version") != bot12.VERSION for r in rows):
        raise ValueError("赛果模型版本不符")
    bot12.annotate(rows, policy, version=VERSION)


def skipped(status):
    return dict(timing="", status=status, captured="", direction="", price="", peers="", activity="",
                est=[""] * 3, score=[""] * 3)


def assess(rows, money=None, noon=None):
    """仅输入盘口、赛程和赛前特征。午报跨预存批次重算限额，早期赛果不变。"""
    if not rows:
        return []
    for r in rows:
        r["opportunity"] = skipped("未留存午间报价" if noon is not None else "不在观察时段")
    try:
        core = engine()
        inputs, selected = [], []
        for r in rows:
            item = {k: r[k] for k in ("sid", "at", "batch", "lg", "eu", "eu_fetched", "pre") if k in r}
            if noon is not None:
                update = noon.get(str(r["sid"]))
                if update and update["at"] == r["at"] and update["eu"] == r["eu"]:
                    item.update(eu_fetched=update["fetched"], pre=update["pre"])
            tag = core.window(item)
            if not tag or (noon is not None and tag != "午间"):
                continue
            if tag == "临场" and money and item["sid"] in money:
                item["money"] = money[item["sid"]]
            inputs.append(item)
            selected.append(r)
        if not inputs:
            return []
        x = np.asarray([r["_x14"] for r in selected], dtype="f4")
        values = core.opportunities(inputs, x, core.matrix(inputs))
        for r, src, v in zip(selected, inputs, values, strict=True):
            v["captured"] = src["eu_fetched"]
            r["opportunity"] = v
    except Exception as exc:
        # 收益层单独失效时必须显式报告，不能将异常归成正常的零候选。
        for r in rows:
            r["opportunity"] = skipped("机会模型不可用")
        return [f"机会模型不可用（{type(exc).__name__}），仅提供赛果预测。"]
    return []


def pct(v):
    return "" if v == "" else f"{v:+.2%}"


def columns(r):
    v = r["opportunity"]
    relation = ("相同" if v["direction"] == r["pick"] else "不同") if v["direction"] else ""
    return [r["outcome_version"], v["timing"], v["captured"], v["peers"], v["activity"],
            v["status"], v["direction"], v["price"], relation, *v["est"], *v["score"]]


def describe(r):
    v = r["opportunity"]
    tag = v["timing"] + " · " if v["timing"] else ""
    if not v["direction"]:
        return tag + v["status"]
    direction = v["direction"]
    estimate = pct(v["est"][LABELS.index(direction)])
    return f"{tag}模拟候选 {direction} @ {v['price']:.2f}，估算净收益率 {estimate}"


def summary(rows):
    a = [r["opportunity"] for r in rows]
    n = sum(bool(v["direction"]) for v in a)
    priced = sum(v["est"][0] != "" for v in a)
    counts = Counter(v["status"] for v in a if not v["direction"])
    reason = "，".join(f"{k} {v} 场" for k, v in counts.items())
    return f"独立机会模型可计价 {priced} 场，模拟候选 {n} 场。" + (reason + "。" if reason else "")
