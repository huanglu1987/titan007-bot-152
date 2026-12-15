"""15.2 正式模型。沿用研究封存，变价仅复核首选，机会不参与赛果。"""
from functools import lru_cache
from pathlib import Path
from datetime import datetime
import sys
import numpy as np

import bot11
import bot12
import bot14
from model import LABELS

ROOT = Path(__file__).resolve().parents[1] / "十五代稳健验证"
VERSION = "15.2"
INFO = ("15.2 变价复核版。赛果结合历史战绩和初赔。最低平均初赔 1.50 至不足 1.80 时使用专项模型。"
        "仅在开赛前 10 至 20 分钟有至少三家可配对报价时复核专项首选，保留原概率。")
DRAW_INFO = "首选由模型决策，可能与概率最高项不同。平局优先表示模型改选平局，不使用统一平局门槛。"
RULE = (bot14.RULE + "午间按 15.2 限额规则观察，折后分数至少 3%，报价不超过 6。"
        "临场按交叉复核规则模拟，分数至少 0.5%，报价不超过 5，还需通过同业核价。"
        "模拟方向不改变赛果，尚未验证稳定盈利。")
COLUMNS = [*bot14.COLUMNS, "初盘首选", "赛果判断依据", "变价配对公司数", "临场复核改选",
           "机会筛选规则", "模拟投入单位"]


@lru_cache(maxsize=1)
def engine():
    folder = str(ROOT / "复算")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import movement152 as m
    if m.R != ROOT or m.digest(ROOT / "研究锁定.json") != "0851e7c44db7b66d91af2b3a9e47d50ccb6b858a93c47cc4560c5cbca07931f8":
        raise ValueError("15.2 研究封存不符")
    return m


def outcomes(rows, x, *, noon=False):
    m = engine()
    cfg = m.params()
    op = m.old.matrix(rows)
    p = bot12.from_matrix(x)[0]
    z = m.base.design(p, op)
    prior = m.q.estimate(p, x, op, m.prev.load_models(), m.load151(), m.guard.guard())
    prob, initial = m.special.infer(z, x, prior["prob"], prior["limited"], cfg["A"])
    selected = initial.copy()
    band = m.special.target(z)
    changed = np.zeros(len(rows), bool)
    peers = np.zeros(len(rows), int)
    ix = np.array([i for i,r in enumerate(rows) if not noon and band[i] and m.old.window(r) == "临场"], int)
    if len(ix):
        ds = m.old.snapshot([rows[i] for i in ix], x[ix], op[ix], "临场")
        peers[ix] = (m.valid(ds["quotes"]) & m.valid(ds["opening"])).sum(1)
        selected[ix], changed[ix], _ = m.update(m.subset(z, ix), ds, prob[ix], initial[ix], m.rule())
    locked = datetime.fromisoformat(m.rd(ROOT / "研究锁定.json")["time"]).strftime("%Y-%m-%d %H:%M:%S")
    for i,r in enumerate(rows):
        basis = "临场变价复核" if changed[i] else "专项初盘" if band[i] else "初盘与战绩"
        r.update(first152=int(selected[i]), initial152=int(initial[i]), basis152=basis,
                 paired152=int(peers[i]), reviewed152=bool(changed[i]), trained=locked,
                 model_version=VERSION, outcome_version=VERSION, _x14=x[i].tolist())
    return prob


def annotate(rows, policy):
    if not rows:
        return
    if any(r.get("model_version") != VERSION or r.get("outcome_version") != VERSION for r in rows):
        raise ValueError("不能混入非 15.2 预测")
    first = np.array([r["first152"] for r in rows])
    if not np.isin(first, [0,1,2]).all():
        raise ValueError("15.2 首选超出范围")
    bot11.annotate_choices(rows, policy, first)
    for r in rows:
        fav = r["favorite"]
        low = LABELS.index(fav) if fav in ("主胜", "客胜") else None
        r["no_win"] = 1 - r["probs"][low] if low is not None else None
        r["loss"] = r["probs"][2-low] if low is not None else None
        r["uncertain"] = low is not None and r["pick"] == fav and r["no_win"] >= .5


def assess(rows, money=None, noon=None):
    if not rows:
        return []
    issues = []
    for r in rows:
        r["opportunity"] = bot14.skipped("未留存午间报价" if noon is not None else "不在观察时段")
    m = engine()
    groups = {tag: [] for tag in m.TIMES}
    for r in rows:
        src = {k:r[k] for k in ("sid","at","batch","lg","eu","eu_fetched","pre") if k in r}
        if noon is not None:
            snap = noon.get(str(r["sid"]))
            if snap and snap["at"] == r["at"] and snap["eu"] == r["eu"]:
                src.update(pre=snap["pre"], eu_fetched=snap["fetched"])
        tag = m.old.window(src)
        if tag and (noon is None or tag == "午间"):
            if tag == "临场" and money and r["sid"] in money:
                src["money"] = money[r["sid"]]
            groups[tag].append((r, src))
    for tag, group in groups.items():
        if not group:
            continue
        try:
            src = [item for r,item in group]
            x = np.asarray([r["_x14"] for r,item in group], dtype="f4")
            ds = m.old.snapshot(src, x, m.old.matrix(src), tag)
            est = m.income.apply(ds, m.prev.load_models()[tag])
            if tag == "临场":
                import confirm152
                confirm152.check()
                trial = confirm152.select(ds, est)
            else:
                trial = m.risk.select(ds, est, dict(m.risk.oldrule(tag), cap=1.), tag)
            ok = m.eligible(ds["quotes"])
            peers = m.valid(ds["quotes"][:,1:]).sum(1)
            for i,(r,item) in enumerate(group):
                pick = trial["pick"][i]
                status = ("缺同期报价" if not ok[i] else "未过门槛" if trial["raw"][i] < 0
                          else "批内限额跳过" if pick < 0 else "模拟候选")
                v = bot14.skipped(status)
                v.update(timing=tag, captured=item["eu_fetched"], peers=int(peers[i]),
                         rule="交叉复核" if tag == "临场" else "午间限额观察",
                         activity=int(ds["activity"][i,1]) if ds["activity"][i,0] else "")
                if ok[i]:
                    v.update(est=est["est"][i].tolist(),
                             score=[float(n) if np.isfinite(n) else "" for n in trial["score"][i]])
                if pick >= 0:
                    v.update(direction=LABELS[pick], price=float(ds["quotes"][i,0,pick]),
                             units=float(trial["amount"][i]))
                r["opportunity"] = v
        except Exception as exc:
            # 交叉复核依赖独立于赛果，故障时保留首选并明确显示未评估。
            for r,_ in group:
                r["opportunity"] = bot14.skipped("机会模型不可用")
            issues.append(f"{tag}机会模型不可用（{type(exc).__name__}），仅提供赛果预测。")
    return issues


def columns(r):
    v = r["opportunity"]
    return [*bot14.columns(r), LABELS[r["initial152"]], r["basis152"], r["paired152"],
            ("是" if r["initial152"] != r["first152"] else "否") if r["reviewed152"] else "",
            v.get("rule",""), v.get("units","")]


def summary(rows):
    unique = [r for r in rows if r["favorite"] != "并列"]
    count = sum(r["reviewed152"] for r in rows)
    changed = sum(r["initial152"] != r["first152"] for r in rows)
    return (f"最低平均初赔唯一 {len(unique)} 场，15.2 首选与其不同 {sum(r['against'] for r in unique)} 场。"
            f"同向但低赔球队胜率未过半 {sum(r['uncertain'] for r in rows)} 场。"
            f"临场变价复核 {count} 场，其中改选 {changed} 场。")
