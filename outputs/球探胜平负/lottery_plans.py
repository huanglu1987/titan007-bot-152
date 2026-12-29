"""Shared contracts for the two alternative 75-line plans and their public results."""
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations, product
import json
import math
import re

GAMES = {'sfc': ('14场胜负彩', 14), 'nine': ('任选9', 9)}
CODES = '310'
LINES = 75
LEDGER = 'lottery-results.json'
PUBLIC = 'https://raw.githubusercontent.com/huanglu1987/titan007-bot-152/reports/'


def choose_nine(prob):
    """Jointly choose nine fixtures and coverage sizes, then keep just the fixture set."""
    import numpy as np
    ranked = np.argsort(-prob, axis=1, kind='stable')
    masses = np.take_along_axis(prob, ranked, axis=1).cumsum(1)
    states = {(0, 1): (0., ())}
    for j, row in enumerate(masses):
        updated = {}
        for (k, cost), (score, selected) in states.items():
            if k + len(prob) - j - 1 >= 9 and ((k, cost) not in updated or score > updated[k, cost][0]):
                updated[k, cost] = score, selected
            if k == 9:
                continue
            for size, mass in enumerate(row, 1):
                key = k + 1, cost * size
                if key[1] > LINES or mass <= 0:
                    continue
                value = score + math.log(mass)
                if key not in updated or value > updated[key][0]:
                    updated[key] = value, selected + (j,)
        states = updated
    return max(states.items(), key=lambda item: (item[1][0], -item[0][1]))[1][1]


def make_plans(entries):
    import numpy as np
    if len(entries) < 9:
        return {}
    numbers = [e['fixture']['number'] for e in entries]
    q = np.asarray([e['model']['tierInput'][1:] for e in entries], dtype=float)
    if q.shape != (len(entries), 3) or not np.isfinite(q).all() or (q < 0).any() or not np.allclose(q.sum(1), 1, atol=1e-6):
        raise ValueError('足彩概率异常')
    q = q / q.sum(1, keepdims=True)
    plans = {}
    for game, (_, n) in GAMES.items():
        if len(entries) < n:
            continue
        chosen = range(14) if n == 14 else choose_nine(q)
        # Extending any discarded prefix cannot outrank all 75 better prefixes
        # when extended by the same suffix. Stable ties use 3,1,0 order.
        prefixes = [(1., '')]
        for j in chosen:
            extended = [(p * v, line + code) for p, line in prefixes for code, v in zip(CODES, q[j])]
            prefixes = sorted(extended, key=lambda pair: -pair[0])[:LINES]
        plans[game] = dict(numbers=[numbers[j] for j in chosen], tickets=[s for _, s in prefixes],
                           cost=2 * LINES, lines=LINES)
    return plans


def validate_plans(issue, generated):
    valid = [m for m in issue['matches'] if 'sid' in m]
    numbers = {m['number'] for m in valid}
    expected = {k for k, (_, n) in GAMES.items() if len(valid) >= n}
    plans = issue['plans']
    if (set(plans) != expected or len({m['sid'] for m in valid}) != len(valid)
            or (issue['state'] == 'complete') != (len(valid) == 14)
            or (issue['state'] == 'closed' and valid)):
        raise ValueError('足彩有效场数或方案不符')
    if any('choices' in m for m in issue['matches']) or 'cost' in issue or 'lines' in issue:
        raise ValueError('新旧方案混用')
    if plans and generated >= datetime.fromisoformat(issue['closing']):
        raise ValueError('足彩方案生成晚于停售')
    for game, plan in plans.items():
        n = GAMES[game][1]
        slots, tickets = plan['numbers'], plan['tickets']
        if (len(slots) != n or sorted(set(slots)) != slots or not set(slots) <= numbers
                or plan['lines'] != LINES or plan['cost'] != 150 or len(tickets) != LINES
                or len(set(tickets)) != LINES or any(not re.fullmatch('[310]{%d}' % n, line) for line in tickets)):
            raise ValueError('足彩场号、金额或75注组合异常')

    if 'merged' in issue:
        if set(issue['merged']) != set(plans):
            raise ValueError('合并表与玩法不符')
        for game, plan in plans.items():
            verify_merged(plan, issue['merged'][game])


def verify_merged(plan, rows):
    expanded = Counter()
    for item in rows:
        cells = item['row']
        if len(cells) != len(plan['numbers']) or any(c not in ('3','1','0','31','30','10','310') for c in cells):
            raise ValueError('复式选项或场号数量异常')
        count = math.prod(map(len, cells))
        if type(item['count']) is not int or count != item['count'] or expanded.total() + count > LINES:
            raise ValueError('复式注数错误')
        expanded.update(map(''.join, product(*cells)))
    if (expanded != Counter(plan['tickets']) or len(expanded) != LINES
            or expanded.total() != plan['lines'] or 2 * expanded.total() != plan['cost']):
        raise ValueError('合并后有漏注、重注、额外组合或金额变化')


def merge_tickets(plan):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    # Enumerate every Cartesian product wholly contained in the original set.
    boxes = {tuple(line): [i] for i, line in enumerate(plan['tickets'])}
    for j in range(len(plan['numbers'])):
        buckets = defaultdict(dict)
        for row, ids in boxes.items():
            buckets[row[:j]+row[j+1:]][row[j]] = ids
        for rest, values in buckets.items():
            for size in (2, 3):
                for subset in combinations([c for c in CODES if c in values], size):
                    row = rest[:j] + (''.join(subset),) + rest[j:]
                    boxes[row] = [i for c in subset for i in values[c]]

    keys = list(boxes)
    matrix = np.zeros((LINES, len(keys)))
    for j, row in enumerate(keys):
        matrix[boxes[row], j] = 1
    constraints = [LinearConstraint(csc_matrix(matrix), 1, 1)]
    # Minimize rows first, then singletons, then additional marks within rows.
    singles = (matrix.sum(0) == 1).astype(float)
    marks = np.array([sum(len(cell)-1 for cell in row) for row in keys])
    for objective in (np.ones(len(keys)), singles, marks):
        solution = milp(objective, integrality=1, bounds=Bounds(0, 1), constraints=constraints,
                        options={'mip_rel_gap': 0.0})
        if not solution.success or solution.mip_gap != 0:
            raise RuntimeError('未能确认最少行数，停止输出合并表')
        optimum = round(solution.fun)
        constraints.append(LinearConstraint(objective, optimum, optimum))
    rows = [dict(row=list(keys[j]), count=len(boxes[keys[j]])) for j in np.flatnonzero(solution.x > .5)]
    rows.sort(key=lambda item: (-item['count'], item['row']))
    verify_merged(plan, rows)
    return rows


def describe(plans, full=False, merged=None):
    lines = ['两种方案任选其一，每注2元。3 主胜，1 平局，0 客胜。']
    for game, (label, _) in GAMES.items():
        plan = plans.get(game)
        if not plan:
            lines.append(label + ' · 有效场次不足')
            continue
        slots = ' '.join(f'{i:02d}' for i in plan['numbers'])
        lines.append(f"**{label} · 75注 · ¥150**　场号 {slots}")
        if merged and game in merged:
            items = merged[game]
            single = sum(r['count'] == 1 for r in items)
            lines.append(f"最少{len(items)}行 · {len(items)-single}行复式＋{single}行单式。每行独立，连写数字全勾，1倍。")
            if game == 'nine':
                blanks = ' '.join(f'{n:02d}' for n in range(1, 15) if n not in plan['numbers'])
                lines.append(f"留空场号 {blanks}")
            table = [f"{i:02d}  {' '.join(r['row'])}  {r['count']}注 {2*r['count']}元"
                     for i, r in enumerate(items, 1)]
            lines.append('```text\n' + '\n'.join(table) + '\n```')
        if full:
            rows = [f'{j:02d}   {s}' for j, s in enumerate(plan['tickets'], 1)]
            lines.extend(['<details><summary>展开' + label + '全部75注，按上方场号从左到右读取</summary>',
                          '```text\n' + '\n'.join(rows) + '\n```', '</details>'])
    return lines


def tracking_summary(records):
    lines = []
    for game, (label, _) in GAMES.items():
        rows = [r for r in records.values() if game in r['games']]
        if not rows:
            continue
        results = [r['results'][game] for r in rows if 'results' in r]
        counts = f'已核 {len(results)} 期，待核 {len(rows)-len(results)} 期'
        top = sum(r['first'] > 0 for r in results)
        counts += f'，全中 {top} 期'
        if game == 'sfc':
            counts += f'，最高13场 {sum(r["best"] == 13 for r in results)} 期'
        lines.append(label + ' · ' + counts)
    done = [r for r in records.values() if 'results' in r]
    if done:
        latest = max(done, key=lambda r: r['number'])
        for game, result in latest['results'].items():
            awards = f"一等奖 {result['first']} 注"
            if game == 'sfc':
                awards += f"，二等奖 {result['second']} 注"
            lines.append(f"第{latest['number']}期 {GAMES[game][0]} · 最高命中 {result['best']} 场，{awards}")
    return lines


def latest_tracking():
    import httpx
    try:
        response = httpx.get(PUBLIC + LEDGER, timeout=6)
        response.raise_for_status()
        return tracking_summary(json.loads(response.content))
    except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError):
        return ['足彩开奖跟踪暂时无法读取，待核。']
