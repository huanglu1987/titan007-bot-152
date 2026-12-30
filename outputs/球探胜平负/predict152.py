"""ORCA 15.2 手动与午报入口。predict.py 是受校验的历史依赖，保留原数据获取与基础导出。"""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import bot11
import bot12
import bot14
import bot152
import predict as p
from league188 import allowed


def eligible(row, backend):
    valid = p.valid_euro(row)
    if not hasattr(backend, "FIXED_BOOKS"):
        return len(valid) >= p.MIN_EU
    day = (datetime.fromisoformat(row["at"]) - timedelta(hours=12)).date().isoformat()
    return all(k in valid and valid[k][3] < day + " 12:00" for k in backend.FIXED_BOOKS)


def scope(backend):
    return getattr(backend, "SCOPE", "至少5家有效欧赔")


def omission_note(rows, backend):
    if not hasattr(backend, "FIXED_BOOKS"):
        return p.omitted_note(rows)
    failed = sum(any("欧赔未取到" in s for s in r.get("notes", [])) for r in rows)
    return f"固定五家有效初赔不齐，已排除 {len(rows)} 场。" + (f"其中 {failed} 场欧赔页未取到。" if failed else "")


def forecast(rows, reference=None, refresh=False, *, noon=False, backend=bot152):
    rows = [r for r in rows if allowed(r)]
    if not rows:
        return [], [], p.now()
    spec = json.loads((p.DIR / "model.json").read_text())
    reference = reference or p.now()
    near = [r for r in rows if not noon and 600 <= (datetime.fromisoformat(r["at"]) - reference).total_seconds() <= 1200]
    money, notes = bot11.activity(near) if near else ({}, [])
    with ThreadPoolExecutor(1) as pool:
        histjob = pool.submit(p.history_at, rows, spec["meta"]["last_page"], reference)
        p.fill_prices(rows, refresh)
        hist, issues = histjob.result()
    for r in rows:
        bot11.opening(r, p.valid_euro(r))
    rows = sorted((r for r in rows if eligible(r, backend) and r["at"] > p.now().strftime(p.FMT)
                   and r.get("eu_fetched") and not r.get("price_late")), key=lambda r:(r["at"], r["sid"]))
    if not rows:
        return [], issues, p.now()
    x = bot12.matrix(hist, rows)
    prob = backend.outcomes(rows, x, noon=noon)
    if hasattr(backend, "FIXED_BOOKS") and reference >= datetime(2026,12,20,21):
        from final57 import attach
        attach(rows, hist, p.CACHE)
    features = p.history_features(hist, rows)
    _, form, independent = p.infer(spec, rows, features, p.context_features(hist, rows))
    near_ids = {r["sid"] for r in near}
    other = [r for r in rows if r["sid"] not in near_ids]
    more, extra = bot11.activity(other) if other else ({}, [])
    old, _, messages = bot11.predict(rows, market=(money | more, notes + extra))
    issues.extend(messages)
    for r,v,h,pure,alt,oldv in zip(rows,prob,features,form,independent,old,strict=True):
        r.update(probs=v.tolist(), probs11=oldv.tolist(), form_probs=pure.tolist(), alt_probs=alt,
                 text=p.percentages(v), quality=p.quality(r,h), samples=int(h[13]),
                 gap=float(np.sort(v)[-1] - np.sort(v)[-2]))
        if h[13] < 3:
            r["notes"].append("至少一队近半年同赛事记录不足3场")
        if r["ah"] and not (r["ou"].keys() & r["ah"].keys()):
            r["notes"].append("同公司大小球缺失，未做逐公司进球估计")
    # 仅在当前批次所有选择完成且仍未开赛时返回。正午汇总统一重算机会额度。
    while rows:
        if not noon:
            notices = backend.assess(rows, money)
        backend.annotate(rows, spec["policy"])
        generated = p.now()
        keep = [r for r in rows if r["at"] > generated.strftime(p.FMT)]
        if len(keep) == len(rows):
            return rows, issues if noon else issues + notices, generated
        rows = keep
    return [], issues, p.now()


def export_csv(path, rows, generated, *, backend=bot152, official_day=None):
    if any(r["model_version"] != backend.VERSION for r in rows):
        raise ValueError("不能合并不同版本的结果")
    with TemporaryDirectory() as tmp:
        raw = Path(tmp) / "市场.csv"
        p.export_csv(raw, rows, generated)
        with raw.open(encoding="utf-8-sig",newline="") as src, path.open("w",encoding="utf-8-sig",newline="") as dst:
            reader = csv.reader(src)
            writer = csv.writer(dst)
            header = next(reader)
            active = "balanced" in rows[0]
            prefix = ["均衡版首选","均衡版主胜概率","均衡版平局概率","均衡版客胜概率","均衡版概率最高项"] if active else []
            if active:
                import tiers
                tiers.assign(rows)
                prefix += tiers.COLUMNS
            new_rule = False
            if active and hasattr(backend, "FIXED_BOOKS"):
                import divergence45
                new_rule = divergence45.apply(rows, generated, official_day=official_day,
                                             folder=p.RESULTS/"每日午报", cache=p.CACHE)
                if new_rule:
                    import swap45
                    swap45.apply(rows)
                    prefix += divergence45.COLUMNS + swap45.COLUMNS
            writer.writerow(prefix + header + backend.COLUMNS + ["赛事编号"])
            for values, row in zip(reader, rows, strict=True):
                if int(values[header.index("比赛ID")]) != row["sid"]:
                    raise ValueError("导出编号不一致")
                ext = backend.columns(row)
                if len(ext) != len(backend.COLUMNS):
                    raise ValueError("模型导出字段不一致")
                writer.writerow(([row["balanced"],*row["fusionBal"],row["peakBal"],*row["tier"]] if active else []) + (divergence45.columns(row) + swap45.columns(row) if new_rule else []) + values + [p.csv_safe(v) for v in ext] + [str(row["lg"])])


def draw_summary(rows, *, backend=bot152):
    first = sum(r["pick"] == "平局" for r in rows)
    second = sum(r["second"] == "平局" for r in rows)
    moved = sum(r["draw_note"] == "平局优先" for r in rows)
    print(f"首选平局 {first} 场（其中平局优先 {moved} 场），次选平局 {second} 场，合计含平局 {first+second} 场。")
    print(backend.INFO, backend.DRAW_INFO)
    print(backend.summary(rows))
    print(bot14.summary(rows), "午间限额观察，临场交叉复核。仅作模拟，未验证稳定盈利。")
    for r in rows:
        if backend.VERSION == "29.3":
            flags = backend.risk_text(r)
            if flags:
                print(r["at"], r["home"], r["away"], "首选", r["pick"], flags)
        elif r["reviewed152"]:
            print(r["at"],r["home"],r["away"],"临场变价复核",p.LABELS[r["initial152"]],"→",r["pick"])
        if r["opportunity"]["direction"]:
            print(r["at"],r["home"],r["away"],"首选",r["pick"],bot14.describe(r),
                  f"模拟投入 {r['opportunity']['units']:.3f} 单位")
    print(bot11.summary(rows))


def main(query, league="", refresh=False, *, backend=bot152):
    start, stop = p.parse_query(query)
    header = (
        "北京时间 "
        + start.strftime(p.FMT)
        + (f" 至 {stop:{p.FMT}}" if stop != start else "")
        + (" · " + league if league else "")
    )
    rows, issues, excluded = p.fixtures(start, stop, league, refresh)
    rows = [r for r in rows if allowed(r)]
    print(header, "· 188项赛事白名单，" + scope(backend), flush=True)
    for item in issues:
        print("注意，" + item)
    if excluded:
        print("已排除 " + "、".join(f"{k} {n} 场" for k, n in excluded.items()))
    if not rows:
        print(
            "未能确认该时段的赛程，不能据此判定没有比赛。"
            if issues
            else "已返回的赛程中没有符合条件的未开赛比赛。"
        )
        return 2 if issues else 0
    if len(rows) > 40:
        print(
            f"已查到 {len(rows)} 场，正在读取球探初盘。仅预测{scope(backend)}的场次。",
            flush=True,
        )
    out, history_issues, generated = forecast(rows, refresh=refresh, backend=backend)
    for item in history_issues:
        print("注意，" + item)
    omitted = [r for r in rows if not r.get("price_late") and not eligible(r, backend)]
    if omitted:
        note = omission_note(omitted, backend)
        print(note)
        issues.append(note)
    late = len(rows) - len(out) - len(omitted)
    if late:
        print(f"查询期间已有 {late} 场到达开赛时间，已排除。")
    if not out:
        print("没有符合条件的赛前预测。")
        return 0
    p.RESULTS.mkdir(exist_ok=True, parents=True)
    name = f"{start:%Y%m%d-%H%M}" + (f"至{stop:%Y%m%d-%H%M}" if start != stop else "")
    if league:
        name += "-" + re.sub(r"[^\w.-]", "_", league)[:30]
    name += f"_{generated:%Y%m%d-%H%M%S}"
    file = p.RESULTS / (name + ".csv")
    export_csv(file, out, generated, backend=backend)
    from report import export_html

    report_file = file.with_suffix(".html")
    export_html(report_file, out, header, generated, issues + history_issues)
    if "balanced" in out[0]:
        from final57 import display
        display(out)
    counts = Counter(r["quality"] for r in out)
    print(f"共 {len(out)} 场 · " + "，".join(f"{k} {v} 场" for k, v in counts.items()))
    print(f"模型 {out[0]['model_version']}，赛果权重锁定于 {out[0]['trained']}。")
    dual = sum(bool(r["second"]) for r in out)
    print(
        f"单选 {len(out) - dual} 场，双选 {dual} 场。双盘齐且首选不同于最低平均初赔的有 {sum(r['notice'] == '首选不同' for r in out)} 场。"
    )
    changes = Counter(r["comparison"] for r in out)
    print(
        f"双盘齐全时，逐场按同样项数对照平均初赔，低赔未入选 {changes['低赔未入选']} 场，"
        f"保留低赔但改选高赔项 {changes['改选高赔项']} 场，双选只换顺序 {changes['只换顺序']} 场。"
    )
    print(
        "仅次选栏有结果时才是双选。最低初赔项为各公司初赔算术平均最低的一项，战绩分歧只作提示。"
    )
    draw_summary(out, backend=backend)
    print("常规时间含补时。欧/亚为可用初盘公司数。")
    print(p.market_counts(out))
    if any("未取到" in s for r in out for s in r["notes"]):
        print("部分初盘页面未取到，明细见结果文件。")
    if hasattr(backend,"top30"):
        backend.top30.table(out,25 if len(out)>50 else None)
    else:
        p.print_table(out if len(out)<=50 else p.highlights(out,25))
    if len(out) > 50:
        print(
            f"此处为节选，优先展示三模型首选一致场次，最多 25 场。完整 {len(out)} 场均已写入文件。"
        )
    print("可筛选的完整预测 " + str(report_file))
    print("原始初盘与预测明细 " + str(file))
    return 0


def cli(backend):
    parser = argparse.ArgumentParser(description=p.HELP)
    parser.add_argument("query", nargs="+")
    parser.add_argument("--league", default="")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    query = " ".join(args.query)
    league = args.league
    try:
        try:
            p.parse_query(query)
        except ValueError:
            if (
                not league
                and len(query.rsplit(None, 1)) == 2
                and re.search(r"[a-zA-Z\u4e00-\u9fff]", query.rsplit(None, 1)[-1])
                and not re.search(r"[:：]", query.rsplit(None, 1)[-1])
            ):
                query, league = query.rsplit(None, 1)
            else:
                raise
        sys.exit(main(query, league, args.refresh, backend=backend))
    except (ValueError, OverflowError) as e:
        print("未生成预测。" + str(e))
        sys.exit(2)
    except (FileNotFoundError, PermissionError) as e:
        print("无法读取模型或保存文件，请核对安装目录。" + str(e))
        sys.exit(1)


if __name__ == "__main__":
    cli(bot152)
