"""北京时间中午日报。预先留存赛前预测，正午再次核对赛程并补齐新增场次。"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import predict as p
import previous_noon
from html import escape
from league188 import allowed
import bot152
import bot293
import predict152 as official
from report import export_html
import lottery14


def outcome_model(start):
    # The current ratings must never be applied to a pre-cutover archive.
    return bot152 if start.date().isoformat() < "2026-12-17" else bot293


def window(day):
    start = datetime(day.year, day.month, day.day, 12)
    return start, start + timedelta(days=1)


def stamp(t):
    return t.strftime(p.FMT)


def identity(r):
    return r["sid"], r["at"], r["home"], r["away"], r["lg"], r["neutral"]


def valid(r, start, end):
    return (
        (outcome_model(start) is bot152 or allowed(r)) and stamp(start) <= r["at"] < stamp(end)
        and r["forecast_at"][:16] < r["at"]
        and all(
            not r.get(k)
            or datetime.fromisoformat(r[k]).astimezone(p.ZONE).strftime(p.FMT) < r["at"]
            for k in ("eu_fetched", "ah_fetched", "money_at")
        )
    )


def omission(r):
    # 留下核对赛程所需的信息，不保存门槛外的预测。
    item = {key: r[key] for key in ("sid", "at", "home", "away", "lg", "neutral")}
    item["notes"] = ["欧赔未取到"] if any("欧赔未取到" in s for s in r.get("notes", [])) else []
    return item


def price_path(start):
    return p.CACHE / "noon" / f"{start.date()}.quotes152.json"


def refresh_prices(start, end):
    """只补采预存比赛的午间报价。分批单独落盘，不改动赛果、初赔和预测时间。"""
    begin = start - timedelta(minutes=5)
    if not begin <= p.now() < start:
        return
    saved = p.cache_get(p.CACHE / "noon" / f"{start.date()}.json", 86400) or {}
    rows = [r for r in saved.get("rows", []) if valid(r, start, end)
            and r.get("model_version") == outcome_model(start).VERSION and official.eligible(r, outcome_model(start))
            and r["at"] > stamp(start) and "281" in r["eu"]]
    path = price_path(start)
    snapshots = p.cache_get(path, 600) or {}
    failures = 0
    with ThreadPoolExecutor(5) as pool:
        for i in range(0, len(rows), 20):
            if p.now() >= start - timedelta(seconds=10):
                break
            tasks = {pool.submit(p.fetch_price, r, "eu", True): r for r in rows[i:i+20]}
            for job in as_completed(tasks):
                r = tasks[job]
                try:
                    data = job.result()
                    tm = datetime.fromisoformat(data["fetched"]).astimezone(p.ZONE).replace(tzinfo=None)
                    if (not begin <= tm < start or data["sid"] != r["sid"] or data["at"] != r["at"]
                            or any(data["eu"].get(k) != q for k, q in r["eu"].items())):
                        failures += 1
                        continue
                    pre = {k: q for k, q in data["pre"].items() if k in r["eu"]}
                    snapshots[str(r["sid"])] = dict(at=r["at"], fetched=data["fetched"], eu=r["eu"], pre=pre)
                except (OSError, ValueError, KeyError, TypeError):
                    failures += 1
            p.cache_put(path, snapshots)
    print(f"已存午间快照 {len(snapshots)} 场，核对未通过 {failures} 场。")


def collect(start, end, preparing):
    cache = p.CACHE / "noon" / f"{start.date()}.json"
    saved = p.cache_get(cache, 86400) or {}
    saved_rows = {r["sid"]: r for r in saved.get("rows", []) if valid(r, start, end)}
    # 取回完整的赛程清单供核对。真正运行预测时仍按机器当前时间剔除所有已开球的场次。
    calendar, issues, exclude = p.fixtures(
        start,
        end - timedelta(minutes=1),
        refresh=True,
        reference=start - timedelta(minutes=1),
    )
    calendar = [r for r in calendar if allowed(r)]
    live = {r["sid"]: r for r in calendar}
    now = p.now()
    keep = {}
    omitted = {
        r["sid"]: r for r in saved.get("omitted", [])
        if r["sid"] in live and identity(r) == identity(live[r["sid"]])
    }
    for sid, r in saved_rows.items():
        if not official.eligible(r, outcome_model(start)):
            if sid in live and identity(r) == identity(live[sid]):
                omitted[sid] = omission(r)
            continue
        if r.get("model_version") != outcome_model(start).VERSION or r.get("outcome_version") != outcome_model(start).VERSION:
            continue
        if start >= datetime(2026,12,21) and not (r.get("balanced") and r.get("fusionBal") and r.get("peakBal")):
            continue
        omitted.pop(sid, None)
        if sid in live:
            if identity(r) == identity(live[sid]):
                keep[sid] = r
        elif any(r["page"] in issue for issue in issues):
            keep[sid] = r
            live[sid] = r
        elif r["at"] <= stamp(now):
            # 开赛后可能移出未开赛表。仅保留之前已保存且未标记推迟、取消或改期的场次。
            latest = p.cache_get(p.CACHE / "next" / (r["page"] + ".json"), 300) or []
            listed = [x for x in latest if x["sid"] == sid]
            if not listed or all(
                identity(x) == identity(r)
                and not any(
                    word in x.get("status", "")
                    for word in ("推迟", "取消", "延期", "待定", "中断")
                )
                for x in listed
            ):
                keep[sid] = r
                live[sid] = r
    if keep:
        issues.extend(saved.get("history_notes", []))
    todo = [
        r for r in calendar
        if r["sid"] not in keep and r["at"] > stamp(now)
        and (r["sid"] not in omitted or preparing)
    ]
    past_notes = list(saved.get("history_notes", []))
    boundary = stamp(start + timedelta(minutes=30))
    rest = [r for r in todo if r["at"] >= boundary]
    groups = [[r for r in todo if r["at"] < boundary]]
    groups.extend(rest[i : i + 180] for i in range(0, len(rest), 180))
    for group in groups:
        if not group:
            continue
        if preparing and p.now() >= start:
            break
        out, notes, tm = official.forecast(group, noon=True, backend=outcome_model(start))
        for r in group:
            if not r.get("price_late") and not official.eligible(r, outcome_model(start)):
                omitted[r["sid"]] = omission(r)
        past_notes.extend(notes)
        issues.extend(notes)
        for r in out:
            r["forecast_at"] = tm.isoformat(sep=" ", timespec="seconds")
            if not valid(r, start, end):
                raise ValueError("不符合赛前时间要求")
            omitted.pop(r["sid"], None)
            keep[r["sid"]] = r
        # 先写入临近正午的比赛。大批量抓取中途出错时，已有的赛前记录仍然可用。
        p.cache_put(
            cache,
            {"rows": list(keep.values()), "omitted": list(omitted.values()),
             "history_notes": sorted(set(past_notes))},
        )
    complete = sorted(
        keep.values(), key=lambda r: (r["at"], -r["major"], r["league"], r["sid"])
    )
    missed = [r for k, r in live.items() if k not in keep and k not in omitted]
    if omitted:
        issues.append(official.omission_note(omitted.values(), outcome_model(start)))
    if preparing and missed:
        issues.append(f"{len(missed)} 场尚未预存，中午将核对并补取未开球的比赛。")
    elif missed:
        issues.append(f"{len(missed)} 场已到开赛时间且未保存赛前预测，未作事后补猜。")
    if not complete and (missed or (issues and not omitted)):
        raise RuntimeError("没有可核实的赛前预测。" + " ".join(issues))
    if preparing and issues and complete:
        print("已保存可以核实的预测，中午将重新核对缺失赛程。")
    return complete, sorted(set(issues)), exclude, missed


def publish(rows, start, end, issues, exclude, missed, *, previous=()):
    rows = [r for r in rows if (outcome_model(start) is bot152 or allowed(r)) and official.eligible(r, outcome_model(start))]
    backend = outcome_model(start)
    if any(r.get("model_version") != backend.VERSION or r.get("outcome_version") != backend.VERSION for r in rows):
        raise ValueError("午报赛果模型不符，拒绝混用旧缓存")
    snapshots = p.cache_get(price_path(start), 86400) or {}
    issues = [*issues, *backend.assess(rows, noon=snapshots)]
    title = f"北京时间 {stamp(start)} 至 {stamp(end)} 前"
    if backend is bot293:
        title += " · 188项赛事白名单，" + bot293.SCOPE
    print(title)
    for line in previous:
        print(line)
    for item in issues:
        print("注意，" + item)
    if exclude:
        print(
            "赛程中另见以下状态，已开球且有赛前记录的仍计入午报。"
            + "、".join(f"{key} {v} 场" for key, v in exclude.items())
        )
    if not rows:
        print(f"球探当前返回的赛程中没有符合条件的常规足球比赛可预测（需{official.scope(backend)}）。")
        return
    if len({r["sid"] for r in rows}) != len(rows) or not all(
        valid(r, start, end) and r.get("model_version") == backend.VERSION for r in rows
    ):
        raise ValueError("比赛编号或开球时间异常，未发布")
    if start >= datetime(2026,12,21) and not all(r.get("balanced") in ("主胜","平局","客胜") and len(r.get("fusionBal",[]))==3 and r.get("peakBal") in ("主胜","平局","客胜") for r in rows):
        raise ValueError("均衡版 正式首选不完整，停止发布")
    policy = json.loads((p.DIR / "model.json").read_text())["policy"]
    backend.annotate(rows, policy)
    time = p.now()
    dest = p.RESULTS / "每日午报"
    dest.mkdir(exist_ok=True, parents=True)
    base = dest / f"{start:%Y%m%d}-1200至{end:%Y%m%d}-1200前"
    table, page = base.with_suffix(".csv"), base.with_suffix(".html")
    for r in rows:
        r["notes"] = list(
            dict.fromkeys([*r["notes"], "赛前预测生成于 " + r["forecast_at"]])
        )
    # 每场记录真实生成时间，避免把正午的汇总时间当成开赛前的预测时间。
    temp = base.with_suffix(".partial.csv")
    official.export_csv(temp, rows, time, backend=backend, official_day=start.date())
    with temp.open(encoding="utf-8-sig", newline="") as file:
        content = list(csv.DictReader(file))
    if len(content) != len(rows):
        raise ValueError("导出场次不一致")
    with temp.open("w", encoding="utf-8-sig", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(content[0]))
        w.writeheader()
        for line, row in zip(content, rows):
            if int(line["比赛ID"]) != row["sid"]:
                raise ValueError("导出编号不一致")
            line["预测时间(北京)"] = row["forecast_at"]
            w.writerow(line)
    html_temp = base.with_suffix(".partial.html")
    export_html(html_temp, rows, title, time, issues)
    markup = html_temp.read_text().replace("，预测生成于 ", "，午报汇总于 ")
    if previous:
        block = "".join(f'<p class="previous-noon">{escape(line)}</p>' for line in previous)
        markup = markup.replace("</h1>", "</h1>"+block, 1)
    if markup.count("<details ") != len(rows):
        raise ValueError("页面场次不一致")
    html_temp.write_text(markup)
    temp.replace(table)
    html_temp.replace(page)
    if missed:
        other = base.with_name(base.name + "-未留存赛前预测.csv")
        with other.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["比赛ID", "北京时间", "赛事", "主队", "客队"])
            for r in missed:
                w.writerow(
                    [p.csv_safe(r[k]) for k in ["sid", "at", "league", "home", "away"]]
                )
        print("未留存的场次清单", other)
    if "balanced" in rows[0]:
        from final57 import display
        display(rows)
    n = len(rows)
    dual = sum(bool(r["second"]) for r in rows)
    print(
        f"模型 {rows[0]['model_version']}，赛前预测 {n} 场，单选 {n - dual} 场，双选 {dual} 场。"
    )
    print(
        "初盘覆盖",
        "，".join(
            f"{k} {v} 场" for k, v in Counter(r["quality"] for r in rows).items()
        ),
    )
    print(p.market_counts(rows))
    official.draw_summary(rows, backend=backend)
    flags = Counter(r["comparison"] for r in rows)
    print(
        f"双盘齐全的比赛中，首选与低赔不同 {sum(r['notice'] == '首选不同' for r in rows)} 场，"
        f"低赔未入选 {flags['低赔未入选']} 场，保留低赔但改选高赔项 {flags['改选高赔项']} 场，"
        f"双选只换顺序 {flags['只换顺序']} 场。"
    )
    print("完整预测", page)
    print("逐场初盘与预测数据", table)
    if n > 12:
        print("以下为节选，结果文件包含全部已生成的预测。")
    if backend is bot293:
        bot293.top30.table(rows,10 if n>12 else None)
    else:
        p.print_table(rows if n<=12 else p.highlights(rows,10))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "publish", "quotes"])
    mode = parser.parse_args().mode
    start, end = window(p.now().date())
    if mode == "quotes":
        refresh_prices(start, end)
        return
    preparing = mode == "prepare"
    if preparing and p.now() >= start:
        print("当日已到中午，跳过过期准备任务。")
        return
    previous = () if preparing else previous_noon.summary(start.date(),p.RESULTS/"每日午报",p.CACHE)
    rows, notes, excluded, missed = collect(start, end, preparing)
    if preparing:
        print(f"{stamp(start)} 至 {stamp(end)} 前，已保存 {len(rows)} 场赛前预测，模型 {outcome_model(start).VERSION}。")
        if notes:
            print("。".join(notes))
    else:
        publish(rows, start, end, notes, excluded, missed, previous=previous)
    # A lottery issue is an independent, fixed 14-match selection that can
    # extend beyond the ordinary report's 24-hour window.
    try:
        lottery14.run(start.date(),prepare=preparing)
    except Exception as exc:
        print(f"足彩14场：官方期次或赛前模型数据核验未完成（{type(exc).__name__}：{exc}），正常足球午报仍有效。")


if __name__ == "__main__":
    main()
