"""整理可复算的球探数据，输出本机训练源和可读初盘明细。"""

import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from collect_odds import load
from download import read, write
from more_odds import TEST, stage
from titan import AS_URL, ASIAN, BASE, EU, ZONE

DIR = Path(__file__).resolve().parent
DATA = DIR / "data"
HISTORY = DATA / "history.jsonl.gz"
MARKET = DATA / "markets.jsonl.gz"


def csv_safe(x):
    if isinstance(x, str) and x.startswith(("=", "+", "-", "@", "\r", "\n", "\t")):
        return "'" + x
    return x


def export_prices(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        cols = [
            "比赛ID",
            "开赛时间(北京)",
            "赛事",
            "主队",
            "客队",
            "中立场",
            "主队进球",
            "客队进球",
            "欧赔家数",
            "让球家数",
            "大小球家数",
        ]
        cols.extend(
            [f"{name}·{k}" for name in EU.values() for k in ("主胜", "平", "客胜", "初盘明细最早时间")]
        )
        cols.extend(
            [
                f"{name}·{k}"
                for kind in [("主水", "让球(正主让)", "客水"), ("大球水位", "大小球", "小球水位")]
                for name in ASIAN.values()
                for k in kind
            ]
        )
        w.writerow(
            cols
            + [
                "赛果页",
                "胜平负页",
                "亚盘与大小球页",
                "欧赔抓取时间",
                "亚盘抓取时间",
                "欧赔页所列开赛时间",
                "备注",
            ]
        )
        for r in rows:
            values = [r[k] for k in ("sid", "at", "league", "home", "away", "neutral", "hg", "ag")] + [
                len(r[k]) for k in ("eu", "ah", "ou")
            ]
            for k, lookup, n in [("eu", EU, 4), ("ah", ASIAN, 3), ("ou", ASIAN, 3)]:
                for code in lookup:
                    values += r[k].get(code, [""] * n)
            values += [
                BASE.format("Over", datetime.fromisoformat(r["page"])),
                f"https://1x2.titan007.com/oddslist/{r['sid']}.htm",
                AS_URL.format(r["sid"]),
                r.get("eu_fetched"),
                r.get("ah_fetched"),
                r.get("listed_time"),
                r.get("note"),
            ]
            assert len(values) == len(cols) + 7
            w.writerow(list(map(csv_safe, values)))


def pack_history(folder):
    rows = [r for r in load(folder) if "室内" not in r["league"] and "沙滩" not in r["league"]]
    if not rows or len({r["sid"] for r in rows}) != len(rows):
        raise ValueError("空历史或存在重复赛事")
    latest = datetime.now(ZONE).strftime("%Y-%m-%d %H:%M")
    if any(r["at"] >= latest for r in rows):
        raise ValueError("已有记录包含未来赛果")
    files = sorted(folder.glob("*.gz"))
    raw = sum(1 for path in files for _ in read(path))
    write(HISTORY, rows)
    summary = {
        "pages": len(files),
        "first_page": files[0].stem,
        "last_page": files[-1].stem,
        "first": rows[0]["at"],
        "last": rows[-1]["at"],
        "raw": raw,
        "usable": len(rows),
        "leagues": len({r["lg"] for r in rows}),
    }
    (DATA / "history.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(summary)


def pack_prices(folder, dev_only=False):
    selected = [r for r in read(HISTORY) if (not dev_only or r["at"] < TEST) and stage(r)]
    summary = Counter()
    for r in selected:
        for k in ("eu", "ah", "ou"):
            r[k] = {}
        for k in ("eu", "ah"):
            p = folder / f"{r['sid']}-{k}.gz"
            if not p.exists():
                summary["missing_" + k] += 1
                r["note"] = r.get("note", "") + ("欧赔未取到 " if k == "eu" else "亚盘未取到 ")
                continue
            v = next(read(p))
            if v["sid"] != r["sid"] or v["at"] != r["at"]:
                raise ValueError("赛程与初盘错配 " + str(r["sid"]))
            for field in ("eu",) if k == "eu" else ("ah", "ou"):
                r[field] = v[field]
            r[k + "_fetched"] = v["fetched"]
            if k == "eu":
                r["listed_time"] = v.get("listed_time")
                if any(q[3] and q[3] >= r["at"] for q in r[k].values()):
                    raise ValueError("出现非赛前报价")
        summary["any"] += int(bool(r["eu"] or r["ah"]))
        summary["both"] += int(bool(r["eu"] and r["ah"]))
        summary["full"] += int(len(r["eu"]) >= 6 and len(r["ah"]) >= 3)
    write(MARKET, selected)
    export_prices(DIR / "初盘与赛果.csv", selected)
    print(len(selected), summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=Path)
    parser.add_argument("--prices", type=Path)
    parser.add_argument("--dev-only", action="store_true")
    args = parser.parse_args()
    if args.days:
        pack_history(args.days)
    if args.prices:
        pack_prices(args.prices, args.dev_only)
