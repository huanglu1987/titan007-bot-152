"""ORCA 赛前预测。复用已封存的十一代 active 权重和首选，不读模拟盈亏。"""
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
import json
import sys

import httpx
import numpy as np

from decisions import choose, price_comparison
from model import LABELS, implied
from signals import adequate, label_market
from titan import ZONE
from 平局专项.policy import alternatives

VERSION = "11.0"
ROOT = Path(__file__).resolve().parent.parent / "十一代成交活跃度"
DRAW_INFO = "平局优先要求平局概率至少 30.3%，距最高项不超过 7.8 个百分点，且主客胜概率差不超过 12.5 个百分点。保留原概率。"


@lru_cache(maxsize=1)
def engine():
    folder = str(ROOT / "复算")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import policy11 as core
    if core.verified11()["primary"] != "active":
        raise ValueError("十一代成交活跃度方案未通过核对")
    return core


def opening(row, valid):
    day = (datetime.fromisoformat(row["at"]) - timedelta(hours=12)).date().isoformat()
    row["batch"] = day
    # 与十一代赛前记录一致，固定午前的公司集合，后续只更新这些公司的报价。
    row["eu"] = {k: q for k, q in valid.items() if q[3] < day + " 12:00"}
    row["pre"] = {k: q for k, q in row.get("pre", {}).items() if k in row["eu"]}


def activity(rows):
    s = engine()
    issues = []
    names = json.loads((ROOT / "数据/实测球队对照.json").read_text())
    try:
        money = s.live7.live_market(rows, datetime.now(ZONE), issues, names)
    except (httpx.HTTPError, OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        issues.append("公开成交数据未取到（" + type(exc).__name__ + "）")
        money = {}
    return money, issues


@lru_cache(maxsize=1)
def technical_history():
    s = engine()
    return list(s.read(s.I / "技术历史.gz"))


def score(rows):
    """按开球时间输入，使用赛前实测同一套取价、技术统计和成交特征。"""
    s = engine()
    if not rows or any(a["at"] > b["at"] for a, b in zip(rows, rows[1:])):
        raise ValueError("十一代需要按开球时间排列的赛程")
    d = s.opening9(rows) | s.quote_matrix(rows, True)
    d["tech"], d["tt"] = s.lagged(rows, technical_history(), s.tech, s.recent_tech, 195)
    if not (d["tt"] <= np.array([s.hour(r["at"]) - 32 for r in rows])[:, None]).all():
        raise ValueError("技术统计时间越界")
    d["fund"] = np.array([s.flow(r, r.get("money"), True) for r in rows])
    d["fund"][:, 5:] = 0.
    pred = s.infer11(d)
    for i, r in enumerate(rows):
        r.update(first11=int(pred["first"][i]), peers11=int(pred["peer"][i]),
                 trades11=int(d["fund"][i, 1]) if r.get("money") else None)
    return pred["prob"]


def predict(rows, market=None):
    rows.sort(key=lambda r: (r["at"], r["sid"]))
    money, issues = activity(rows) if market is None else market
    for r in rows:
        entry = money.get(r["sid"])
        if entry:
            seen = datetime.fromisoformat(entry["captured_at"])
            if entry["end"] <= seen.timestamp() <= datetime.now(ZONE).timestamp() and (
                seen.astimezone(ZONE).strftime("%Y-%m-%d %H:%M") < r["at"]
            ):
                r["money"] = entry
    p = score(rows)
    for r in rows:
        # 保存统计数量、采集时间及关联标识。无需向午报写入原始逐笔成交。
        item = r.pop("money", {})
        r["money_at"] = item.get("captured_at", "")
        r["market_id"] = item.get("eid", "")
        r["quote_mode"] = "近期报价" if r["peers11"] >= 3 else "初赔"
        n = r["trades11"]
        status = "无可核实成交数据" if n is None else f"达标成交 {n} 笔"
        r["notes"].append(f"十一代对照采用{r['quote_mode']}，参考公司 {r['peers11']} 家，{status}")
    stamp = json.loads((engine().J / "模型锁定.json").read_text())["when"]
    return p, stamp[:19].replace("T", " "), issues


def summary(rows):
    recent = sum(r["peers11"] >= 3 for r in rows)
    seen = sum(r["trades11"] is not None for r in rows)
    active = sum((r["trades11"] or 0) >= 3 for r in rows)
    return (f"十一代对照采用近期报价 {recent} 场，初赔 {len(rows)-recent} 场。"
            f"取得成交数据 {seen} 场，其中至少 3 笔达标成交 {active} 场。")


def annotate(rows, policy):
    """只重算双选名额和报告字段。每个首选必须与十一代原始输出一致。"""
    if not rows:
        return
    if any(r.get("model_version") != VERSION for r in rows):
        raise ValueError("拒绝混入其他版本的预测")
    p = np.asarray([r["probs"] for r in rows])
    first = engine().first9(None, p)
    if not np.array_equal(first, [r["first11"] for r in rows]):
        raise ValueError("首选与十一代封存记录不符")
    annotate_choices(rows, policy, first)


def annotate_choices(rows, policy, first):
    """首选已由各版模型锁定。此处只分配次选名额和解释与市场的差别。"""
    p = np.asarray([r["probs"] for r in rows])
    full = np.array([adequate(r) for r in rows])
    dual = choose(rows, p, policy)
    second, scores = alternatives(p, first, full, dual, policy["draw"])
    selected = np.lexsort(([r["sid"] for r in rows], -scores))[:int(dual.sum())]
    if (scores[selected] < 0).any() or not full[selected].all():
        raise ValueError("双选名额与数据条件不符")
    mask = np.zeros(len(rows), bool)
    mask[selected] = True
    for r, prob, i, j, pair, ok in zip(rows, p, first, second, mask, full):
        raw = int(prob.argmax())
        pick, other = LABELS[i], LABELS[j] if pair else ""
        m = label_market(r)
        avg = np.mean([q[:3] for q in r["eu"].values()], axis=0)
        fair = implied(r["eu"])[0]
        unique = m >= 0
        diff = bool(unique and np.argmax(r["form_probs"]) != m)
        drop = float(fair[m] - prob[m]) if unique else None
        against = bool(unique and m != i)
        note = ("数据不足" if not ok else "初赔并列" if not unique else "首选不同" if against
                else "热门下调" if diff and drop >= .025 else "战绩分歧" if diff else "同向")
        r.update(pick=pick, second=other, raw_pick=LABELS[raw],
                 draw_note=("平局优先" if i == 1 and raw != i else "平局概率最高" if i == 1
                            else "平局次选" if other == "平局" else ""),
                 choice=pick + (" / " + other if pair else ""),
                 combined=float(prob[i] + (prob[j] if pair else 0)),
                 favorite=LABELS[m] if unique else "并列", against=against, diff_form=diff,
                 edge=float(prob[i] - fair[i]) if unique else None, favorite_drop=drop,
                 market_probs=fair.tolist(), market_avgs=avg.tolist(), notice=note,
                 comparison=price_comparison(avg if ok else None, pick, other))
