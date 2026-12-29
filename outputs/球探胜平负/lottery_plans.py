"""Shared contracts for the two alternative 75-line plans and their public results."""
from datetime import datetime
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


def describe(plans, full=False):
    lines = ['两种方案任选其一，每注2元。3 主胜，1 平局，0 客胜。']
    for game, (label, _) in GAMES.items():
        plan = plans.get(game)
        if not plan:
            lines.append(label + ' · 有效场次不足')
            continue
        slots = ' '.join(f'{i:02d}' for i in plan['numbers'])
        lines.append(f"**{label} · 75注 · ¥150**　场号 {slots}")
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
