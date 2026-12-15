"""追加分层样本。仅用赛事编号、时间、比赛号选场，和 2.0 的 7918 场去重。"""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from collect_odds import chosen, fetch_all
from download import read

EXTRA = {
    "1122",
    "250",
    "358",
    "137",
    "242",
    "17",
    "119",
    "10",
    "700",
    "129",
    "415",
    "32",
    "303",
    "12",
    "7",
    "131",
    "40",
    "130",
    "273",
    "35",
    "159",
    "121",
    "127",
    "1",
    "693",
    "1355",
    "1864",
    "2187",
    "192",
    "350",
    "81",
    "51",
    "153",
    "165",
    "146",
    "308",
}
TEST = "2026-10-01"


def stage(row):
    if chosen(row):
        return "v2"
    if row["lg"] not in EXTRA or row["at"] < "2024-08-01":
        return ""
    h = hashlib.sha256(("expand3|" + str(row["sid"])).encode()).hexdigest()
    bucket = int(h[:8], 16) % 1000
    if row["at"] < TEST:
        return "dev" if bucket < 70 else ""
    return "new_test" if bucket < 570 else ""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("history", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--stage", choices=("dev", "new_test", "all"), default="all")
    args = parser.parse_args()
    jobs = {"dev": [], "new_test": []}
    for r in read(args.history):
        if r["lg"] in EXTRA:
            k = stage(r)
            if k in jobs:
                jobs[k].append(r)
    print("planned", {k: len(v) for k, v in jobs.items()}, flush=True)
    for k, rows in jobs.items():
        if args.stage in ("all", k):
            print(k, len(rows), Counter(r["league"] for r in rows).most_common(10), flush=True)
            fetch_all(args.cache, rows)
