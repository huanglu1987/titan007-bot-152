"""初始欧赔的绝对值和前两项差值均按未展示舍入的公司均值判断。"""
from bisect import bisect_right
from model import LABELS

PRICE_CUTS = (1.50, 1.80, 2.10, 2.40)
DIST_CUTS = (0.15, 0.40, 0.80, 1.50)


def ranges(cuts):
    return (
        f"<{cuts[0]:.2f}",
        *(f"{x:.2f}–<{y:.2f}" for x, y in zip(cuts, cuts[1:])),
        f"≥{cuts[-1]:.2f}",
    )


PRICE_BANDS = ranges(PRICE_CUTS)
DIST_BANDS = ranges(DIST_CUTS)


def describe(avgs):
    if avgs is None:
        return ("", "", "", "", "无欧赔", "无欧赔")
    order = sorted(range(3), key=avgs.__getitem__)
    first, other, last = (avgs[i] for i in order)
    diff = round(other - first, 10)
    runner = "并列" if diff <= 1e-10 or last - other <= 1e-10 else LABELS[order[1]]
    return (
        round(first, 6), runner, round(other, 6), round(diff, 6),
        PRICE_BANDS[bisect_right(PRICE_CUTS, round(first, 10))],
        DIST_BANDS[bisect_right(DIST_CUTS, diff)],
    )
