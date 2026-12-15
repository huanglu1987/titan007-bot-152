"""分档诊断以 3.1 作为正式输出，不在这里改写它的首选、次选和概率。"""
from model import LABELS
from odds_bands import DIST_BANDS, PRICE_BANDS, describe

COLUMNS = [
    "最低平均初赔", "次低平均初赔项", "次低平均初赔", "次低减最低",
    "低赔绝对值档", "赔率差距档", "正式首选概率达60%", "分档试验首选", "分档试验次选",
    "分档试验主胜", "分档试验平局", "分档试验客胜",
]


def trial(row, bands):
    first, second = row["pick"], row["second"]
    p, a, h = row["probs"], row.get("alt_probs"), row["form_probs"]
    if (a is None or len(row["eu"]) < 6 or len(row["ah"]) < 3
            or not row["ah"].keys() & row.get("ou", {}).keys() or not bands[3]):
        return first, second, p
    x, y = PRICE_BANDS.index(bands[4]), DIST_BANDS.index(bands[5])
    weight = .65 * min((0, .10, .40, .75, 1)[x], (1, .9, .65, .3, .05)[y])
    if a.index(max(a)) != h.index(max(h)):
        weight *= .3
    q = [v + weight * (.75 * u + .25 * f - v) for v, u, f in zip(p, a, h)]
    draw = x >= 3 and y <= 2 and a[1] >= .25 and q[1] >= .29 and max(q) - q[1] <= .09
    new = "平局" if first == "平局" or draw else LABELS[q.index(max(q))]
    return new, first if second and new != first else second, q


def columns(row):
    bands = describe(row["market_avgs"])
    first, second, q = trial(row, bands)
    high = row["probs"][LABELS.index(row["pick"])] >= .60
    return [*bands, "是" if high else "否", first, second, *(f"{v:.4%}" for v in q)]
