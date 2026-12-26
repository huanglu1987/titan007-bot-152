"""单文件本地报告。筛选和排序不联网。"""

from datetime import date
from html import escape

import bot14
import bot152
import bot293
from model import LABELS
from titan import AS_URL, ASIAN, BASE, EU
from band_view import columns as band_columns
from odds_bands import DIST_BANDS, PRICE_BANDS

CSS = """
:root{font-family:"PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif;color:#142b39;background:#f1f5f6;font-size:15px;font-variant-numeric:tabular-nums;--h:#087963;--d:#9b6110;--a:#4657ac}
.signal{font-size:12px;line-height:1.4;color:#586975;margin-top:7px}.signal em{font-style:normal;color:#a85124;font-weight:600}.pick small{font-size:12px;font-weight:500;display:block;margin-top:6px;white-space:nowrap;color:#274552}.pick.dual{border:1px solid #96b8b4}
.explain{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:13px 0 7px;color:#435465;font-size:13px}.explain b{color:#125968}.comp{max-width:620px;margin-bottom:8px}.comp tbody tr:first-child{font-weight:600;color:#075751}
*{box-sizing:border-box}body{margin:0}header{background:#103641;color:white;padding:32px max(18px,calc((100% - 1120px)/2)) 27px}
main{max-width:1156px;margin:auto;padding:0 18px 50px}small,.muted{color:#546773}h1{margin:9px 0 8px;line-height:1.28;font-size:30px;font-weight:700}
header .over{color:#8be2cf;font-weight:650;letter-spacing:.08em;font-size:13px}
header p{margin:4px 0;color:#cee0e3}p{line-height:1.65}
.tools{display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:20px 0 12px}input,select,button{color:#142b39;border:1px solid #ccd9df;background:white;font:inherit;padding:9px 12px;border-radius:8px}
select,button,summary{cursor:pointer}input{flex:1;min-width:180px}button{background:#e0ebed}button:hover{background:#d1dfe3}
#visible{font-size:13px;color:#385a61;display:block;padding:3px 0 10px}
details{background:white;margin-bottom:9px;border:1px solid #dce6e9;border-radius:12px}
details[open]{border-color:#659c99}summary{list-style:none}summary::-webkit-details-marker{display:none}
.grid{display:grid;grid-template-columns:80px minmax(152px,1fr) minmax(242px,1fr) 94px 103px 16px;gap:14px;align-items:center}
summary.grid{padding:17px 20px}summary::after{content:'＋';text-align:center;color:#397178;font-size:17px}details[open] summary:after{content:'−'}
summary:hover{background:#f8fbfb;border-radius:12px}.time{font-size:20px;font-weight:620;line-height:1.25}.time small,.tm small,.src small{display:block;font-weight:400;font-size:13px;margin-top:4px}.tm{font-size:16px;font-weight:600;overflow-wrap:anywhere}.tm i{color:#6e7e87;font-style:normal;font-weight:400;margin:0 .4em;font-size:13px}
.values{display:flex;justify-content:space-between;gap:5px;font-size:14px}.values span{white-space:nowrap}.bar{display:flex;gap:2px;height:7px;margin-top:9px;border-radius:3px;overflow:hidden}.bar b{min-width:1px}
.h{color:var(--h)}.d{color:var(--d)}.a{color:var(--a)}.bar b{background:currentColor}
.pick{font-size:16px;justify-self:center;padding:6px 12px;border-radius:7px;background:#eef2f7;text-align:center}.pick.h{background:#dff4ed}.pick.d{background:#fff1d9}.pick.a{background:#ebedff}
.src{font-size:14px}.warn{color:#995f14}.more{border-top:1px solid #e0e9ed;margin:0 20px;padding:12px 0 18px}
.tables{display:grid;grid-template-columns:1fr 1fr;gap:24px}table{width:100%;text-align:right;font-size:14px;border-collapse:collapse}
th,td{padding:7px;border-bottom:1px solid #e5edef}th{font-weight:500;color:#546773;background:#f5f9f9}th:first-child,td:first-child{text-align:left}
caption{text-align:left;color:#12333a;font-weight:600;padding:8px 0}a{color:#076f68;text-decoration:underline;text-underline-offset:3px}a+a{margin-left:18px}
.more p,footer p{font-size:13px;color:#536a77;margin:9px 0 0}footer{margin-top:23px;border-top:1px solid #ccdadd;padding-top:10px}
@media(max-width:900px){.grid{grid-template-columns:75px 1fr 76px;gap:14px 10px}.dist{grid-column:1/3;grid-row:2}.src{grid-area:2/3;text-align:center}.pick{grid-area:1/3}summary.grid{padding:14px}summary:after{display:none}.tm{font-size:15px}.time{font-size:18px}.tables{grid-template-columns:1fr;gap:10px}.more{margin:0 13px}.src small{font-size:12px}}
@media(max-width:530px){header{padding:23px 15px 18px}main{padding:0 10px 32px}h1{font-size:25px}header p{font-size:13px}input,select,button{font-size:14px;padding:8px}input{flex-basis:100%}.values{font-size:12px}.grid{grid-template-columns:59px 1fr 68px;gap:12px 8px}.pick{font-size:14px;padding:5px 10px}.tm{font-size:14px}.src{font-size:12px}.more th,.more td{padding:6px 3px;font-size:12px}}
"""
CSS += """
details[data-tags~="triple"]{border-left:5px solid #147a61;background:#f3fcf8}
.consensus{display:inline-block;color:#07563f;background:#d6f4e8;padding:3px 9px;border-radius:6px;font-size:14px}
"""
JS = """
const get=id=>document.getElementById(id), list=get('list'), cards=[...list.querySelectorAll('details')];
function filter(){
 const q=get('q').value.trim().toLowerCase(), pick=get('pick').value, scope=get('scope').value, tag=get('tag').value;
 let n=0;
 for(const card of cards){
 const ok=['price','distance','trial'].every(k=>!get(k).value||card.dataset.tags.split(' ').includes(get(k).value))&&card.dataset.text.toLowerCase().includes(q)&&(!pick||card.dataset.pick===pick)&&(!scope||card.dataset.scope===scope||card.dataset.odds===scope)&&(!tag||card.dataset.tags.split(' ').includes(tag));
 card.hidden=!ok;if(ok)n++;
 }
 get('visible').textContent='显示 '+n+' / '+cards.length+' 场　·　展开比赛可查各公司初盘和数据来源';
}
function order(){
 const k=get('order').value;
 const agree=c=>['triple','pair30','distinct30','incomplete30'].findIndex(t=>c.dataset.tags.split(' ').includes(t));
 cards.sort((a,b)=>(k==='agree'?agree(a)-agree(b):k==='i'?0:+b.dataset[k]-a.dataset[k])||+a.dataset.i-b.dataset.i);
 list.append(...cards);
}
get('q').addEventListener('input',filter);
for(const id of ['pick','scope','tag','price','distance','trial'])get(id).addEventListener('change',filter);
get('order').onchange=order;
get('reset').onclick=()=>{get('q').value='';for(const id of ['scope','pick','tag','order','price','distance','trial']) get(id).selectedIndex=0;order();filter();};
order();filter();
"""


def price_table(r, field):
    label, columns, companies = {
        "eu": ("胜平负初赔", ["主胜", "平局", "客胜"], EU),
        "ah": ("初始让球 · 正数为主让", ["主水", "让球", "客水"], ASIAN),
        "ou": ("初始大小球", ["大球", "球数", "小球"], ASIAN),
    }[field]
    head = "".join("<th>" + name + "</th>" for name in ["公司", *columns])
    body = ""
    for cid, name in companies.items():
        if cid not in r[field]:
            continue
        vals = r[field][cid][:3]
        cells = "".join(f"<td>{x:.2f}</td>" for x in vals)
        body += f"<tr><td>{escape(name)}</td>{cells}</tr>"
    return (
        f"<table><caption>{label}</caption><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
        if body
        else ""
    )


def comparisons(r):
    rows = ""
    for name, key in [
        ("正式预测", "probs"),
        ("十一代对照", "probs11"),
        ("旧版纯战绩", "form_probs"),
        ("亚盘与战绩，不用欧赔", "alt_probs"),
        ("欧赔去水均值", "market_probs"),
    ]:
        v = r.get(key)
        if v is not None:
            rows += (
                "<tr><td>"
                + name
                + "</td>"
                + "".join(f"<td>{p:.1%}</td>" for p in v)
                + "</tr>"
            )
    text = ""
    if r["market_avgs"]:
        text = (
            "各公司平均初赔为 "
            + " / ".join(f"{q:.3f}" for q in r["market_avgs"])
            + "。"
        )
    if r["favorite_drop"] is not None:
        d = -100 * r["favorite_drop"]
        text += (
            f"相对去水均值，低赔项（{r['favorite']}）的概率变化为 {d:+.1f} 个百分点。"
        )
    if r.get("probs11"):
        text += "十一代对照首选为" + ("主胜", "平局", "客胜")[r["first11"]] + "。"
    if r["second"]:
        text += f"首选与次选合计概率 {r['combined']:.1%}。"
    return (
        '<table class="comp"><caption>各模型判断与初赔对照</caption><thead><tr><th>依据</th>'
        "<th>主胜</th><th>平局</th><th>客胜</th></tr></thead><tbody>"
        + rows
        + "</tbody></table><p>"
        + text
        + "</p>"
    )


def card(i, r, band):
    e, a = len(r["eu"]), len(r["ah"])
    scope = "ok" if r["quality"] == "双盘齐" else ("less" if e or a else "none")
    pick = r["pick"]
    cls = {"主胜": "h", "平局": "d", "客胜": "a"}[pick]
    league, home, away = map(escape, (r["league"], r["home"], r["away"]))
    key = " ".join([league, home, away, r["at"]])
    pct = "".join(
        f'<span class="{c}">{tag} <strong>{v}</strong></span>'
        for tag, c, v in zip("胜平负", "hda", r["text"])
    )
    bars = "".join(
        f'<b class="{c}" style="flex:{v:.6f}"></b>' for c, v in zip("hda", r["probs"])
    )
    neutral = " · 中立场" if r["neutral"] else ""
    warn = " warn" if scope != "ok" else ""
    notes = "。".join(map(escape, sorted(r["notes"])))
    notes = f"<p>{notes}</p>" if notes else ""
    sid = r["sid"]
    links = [
        (BASE.format("Next", date.fromisoformat(r["page"])), "球探赛程"),
        (f"https://1x2.titan007.com/oddslist/{sid}.htm", "欧赔页"),
        (AS_URL.format(sid), "赛前分析页"),
    ]
    sources = "".join(
        f'<a target="_blank" rel="noopener noreferrer" href="{url}">{name}</a>'
        for url, name in links
    )
    dual = "dual" if r["second"] else "single"
    tags = [dual]
    low, runner, nxt, dist, level, interval, high, alt, alt2, *_ = band
    if low != "":
        tags += ["px" + str(PRICE_BANDS.index(level)), "dx" + str(DIST_BANDS.index(interval))]
    else:
        tags.append("absent")
    if high == "是":
        tags.append("over60")
    if alt == "平局":
        tags.append("trialdraw")
        if pick != alt:
            tags.append("extradraw")
    if alt != pick:
        tags.append("trialchange")

    if r["pick"] == "平局" or r["second"] == "平局":
        tags.append("withdraw")
    if r["draw_note"] == "平局优先":
        tags.append("move")
    if r["second"] == "平局":
        tags.append("drawsecond")
    if r.get("against"):
        tags.append("against")
    if r.get("uncertain"):
        tags.append("uncertain")
    if r["comparison"] == "低赔未入选":
        tags.extend(["exclude", "changed"])
    if r["comparison"] == "改选高赔项":
        tags.append("changed")
    if r["comparison"] == "只换顺序":
        tags.append("swap")
    if r["notice"] == "热门下调":
        tags.append("drop")
    if r["diff_form"] and scope == "ok":
        tags.append("form")
    risk = (
        r["favorite_drop"] if scope == "ok" and r["favorite_drop"] is not None else -1
    )
    secondary = "<small>次选 " + r["second"] + "</small>" if r["second"] else ""
    info = r["notice"]
    if r["comparison"] in ("低赔未入选", "改选高赔项", "只换顺序", "次低并列"):
        info = ("" if info == "同向" else info + " · ") + r["comparison"]
    if r["notice"] in ("首选不同", "热门下调") or "changed" in tags:
        info = "<em>" + info + "</em>"
    hint = (
        ("低赔 " + r["favorite"] + " · " + info)
        if r["market_probs"]
        else "无欧赔 · 无法对照"
    )
    if r.get("model_version") == bot293.VERSION:
        flags = bot293.risk_text(r)
        if r["cold33"] == "是":
            tags.append("cold33")
        if r["draw313"] == "是":
            tags.append("draw313")
        if flags:
            hint += "<br><em>" + escape(flags) + "</em>"
        if r["prior19"] != r["first293"]:
            hint += f"<br>反向复核 {LABELS[r['prior19']]} → {pick}"
        if pick != r["raw_pick"] and pick != "平局":
            hint += f"<br>概率最高为{r['raw_pick']}"
    if r.get("model_version") == bot152.VERSION:
        hint += "<br>" + escape(r["basis152"])
        if r["reviewed152"]:
            tags.append("reviewed")
            hint += f" · 配对 {r['paired152']} 家 · 初盘首选 {LABELS[r['initial152']]}"
            if r["first152"] != r["initial152"]:
                tags.append("revised")
                hint += f" → <em>{pick}</em>"
        if pick != r["raw_pick"] and pick != "平局":
            hint += f" · 概率最高为{r['raw_pick']}"
    if r["draw_note"] == "平局优先":
        hint += f"<br><em>平局优先</em> · 概率最高为{r['raw_pick']}"
    elif r["draw_note"]:
        hint += " · " + r["draw_note"]
    if low != "":
        hint += f"<br>最低 {low:.4f}　差距 {dist:.4f}"
    if r.get("no_win") is not None:
        hint += f"<br>低赔球队不胜 {r['no_win']:.1%}　其中输球 {r['loss']:.1%}"
        if r["uncertain"]:
            hint += " · <em>同向但胜率未过半</em>"
    if "top30" in r:
        d = r["top30"]
        flag = bot293.top30.flag(r)
        tags.append({"分歧":"split5","一致":"agree5","未覆盖":"missing5"}[flag])
        if flag=="未覆盖":
            lead = f"29.3 {pick}　Top30 未覆盖 · {escape(d['missing'])}"
        else:
            lead = (f'29.3 与 Top30 同选 {pick}' if flag=="一致"
                    else f"<em>{bot293.top30.relation(r)} · 29.3 {pick}　Top30 {d['pick']}</em>")
            if d["backup"]:
                lead += f"<br><b>Top30 次选 {d['backup']}</b>"
                tags.append("dual30")
            if bot293.top30.relation(r)=="交叉一致":
                tags.append("cross30")
            lead += (f"<br>Top30 得分（胜/平/负） {bot293.top30.values(d)}"
                     f"<br>基础5场 {d['counts']} · 全部30场 {d['all_counts']}"
                     f"<br>强参考 {d['strong']} 场 {d['strong_counts']} · 前两名相对分差 {d['gap']:.2%}")
            notes += (f"<p>双重匹配 Top30 首选 {d['pick']}。匹配库 {d['size']} 场（{d['source']}）。"
                      f"基础5场赛果 {' / '.join(d['results'])}。模式符合至少四项才计入强参考。</p>")
        u = r["pure30"]
        group = bot293.pure30.group(r)
        tags.append(("triple","pair30","distinct30","incomplete30")[bot293.pure30.GROUPS.index(group)])
        badge = f'<b class="consensus">★ 三方一致 · {pick}</b>' if group=="三方一致" else f"<b>{group}</b>"
        third = ("纯初赔 "+u["pick"]+(" · 次选 "+u["second"] if u["second"] else "")+
                 " · 30场 "+u["counts"]) if "pick" in u else "纯初赔未覆盖 · "+escape(u["missing"])
        if "pick" in u:
            notes += f"<p>纯初赔历史库 {u['size']} 场（{escape(u['source'])}）。相似30场编号 {' / '.join(map(str,u['ids']))}。</p>"
        hint = badge+"<br>"+third+"<br>"+lead+"<br>"+hint
    if alt != pick:
        hint += "<br><em>分档试验首选 " + alt + (" · 次选 " + alt2 if alt2 else "") + "</em>"
    extra = ""
    if "opportunity" in r:
        v = r["opportunity"]
        message = escape(bot14.describe(r))
        if v.get("rule"):
            message = escape(v["rule"]) + " · " + message
        if v["direction"]:
            tags.append("candidate")
            if v.get("units"):
                message += f" · 模拟投入 {v['units']:.3f} 单位"
            message = f"<em>{message}</em>"
        if v["est"][0] != "":
            tags.append("valued")
            estimates = " / ".join(map(bot14.pct, v["est"]))
            scores = " / ".join(bot14.pct(s) or "—" for s in v["score"])
            extra += (f"<p>主胜 / 平局 / 客胜的模拟净收益率估计为 {estimates}，折后分数为 {scores}。"
                      f"另有 {v['peers']} 家参考公司，报价采集于 {escape(v['captured'])}。</p>")
        hint += "<br>独立机会 · " + message
    if low != "":
        extra += (
            f"<p>低赔档 {escape(level)}　次低项 {runner} {nxt:.4f}　差距档 {escape(interval)}。</p>"
        )
    return f"""<details data-i="{i}" data-peak="{r["probs"][("主胜", "平局", "客胜").index(pick)]:.8f}" data-draw="{r["probs"][1]:.8f}" data-gap="{r["gap"]:.8f}" data-text="{key}" data-pick="{pick}" data-scope="{scope}" data-odds="{'five' if e == 5 else 'six' if e >= 6 else 'few'}" data-tags="{" ".join(tags)}" data-risk="{risk:.8f}">
    <summary class="grid">
    <div class="time">{r["at"][11:]}<small>{r["at"][5:10]}</small></div>
    <div class="tm">{("<b>均衡版首选 "+escape(r["balanced"])+(" ◆" if r["peakBal"]!=r["balanced"] else "")+"</b><small>"+"｜".join(k+" "+v for k,v in zip(("主胜","平局","客胜"),r["fusionBal"],strict=True))+"</small>") if "balanced" in r else ""}{home}<i>对</i>{away}<small>{league}{neutral}</small></div>
    <div class="dist">{"<small>29.3 对照概率</small>" if "balanced" in r else ""}<div class="values">{pct}</div><div class="bar">{bars}</div><div class="signal">{hint}</div></div>
    <strong class="pick {cls} {dual}">{pick}{secondary}</strong>
    <div class="src{warn}">{r["quality"]}<small>欧 {e} · 亚 {a}</small></div></summary>
    <section class="more">{comparisons(r)}{extra}<div class="tables"><div>{price_table(r, "eu")}</div>
    <div>{price_table(r, "ah")}{price_table(r, "ou")}</div></div>
    <p>最高与次高概率相差 {r["gap"] * 100:.1f} 个百分点。两队最近半年同赛事样本较少的一方有 {r["samples"]} 场记录（最多计 6 场）。</p>{notes}
    <p>{sources}</p></section></details>"""


def export_html(path, rows, header, generated, issues):
    if rows and "tier" in rows[0]:
        from dashboard import local_page

        # Both the regular query and noon publisher save the paired CSV first.
        path.write_text(local_page(path.with_suffix(".csv"), header, generated, issues, len(rows)),
                        encoding="utf-8")
        return
    import bot11, bot12
    count = len(rows)
    current = rows[0].get("model_version") == bot11.VERSION
    model_note = bot11.summary(rows) if current else ""
    draw_info = bot11.DRAW_INFO if current else "平局优先要求平局概率至少 31%，距最高项不超过 6 个百分点，且有数据支持。"
    timing = "基础权重锁定于" if current else "训练于"
    model_info = ("十一代采用预测时可见的午前初赔、近期报价、历史技术统计和可核实的成交活跃度。"
                  "不使用资金买卖方向。亚盘和纯战绩对照只供参考。成交数据来自 Polymarket 公共市场。"
                  if current else "")
    opportunity_filters = ""
    if rows[0].get("model_version") in (bot12.VERSION, bot14.VERSION):
        model_note = bot12.summary(rows)
        timing = "权重锁定于"
        draw_info = bot12.DRAW_INFO
        model_info = bot12.INFO + "十一代的近期报价及成交活跃度只供对照。低赔球队不胜包括平局和输球，初赔并列或平赔最低时留空。"
    if rows[0].get("model_version") == bot14.VERSION:
        timing = "赛果权重锁定于"
        model_note += f"</p><p>{escape(bot14.summary(rows))}</p><p>{bot14.INFO}"
        model_info += bot14.RULE + "折后分数达到 3% 且报价不超过 8 才可进入模拟筛选。"
        opportunity_filters = '<option value="candidate">模拟候选</option><option value="valued">机会可计价</option>'
    if rows[0].get("model_version") == bot152.VERSION:
        timing = "赛果权重锁定于"
        model_note = f"{escape(bot152.summary(rows))}</p><p>{escape(bot14.summary(rows))}模拟机会单列，未证实稳定盈利。"
        draw_info = bot152.DRAW_INFO
        model_info = bot152.INFO + bot152.RULE + "折后分数空缺表示缺少合格报价或未通过核价、限价。"
        opportunity_filters = ('<option value="candidate">模拟候选</option><option value="valued">机会可计价</option>'
                               '<option value="reviewed">临场已复核</option><option value="revised">临场改选</option>')
    if rows[0].get("model_version") == bot293.VERSION:
        timing = "首选权重锁定于"
        model_note = f"{escape(bot293.summary(rows))}</p><p>{escape(bot14.summary(rows))}15.2 模拟机会单列，未证实稳定盈利。"
        draw_info = bot293.DRAW_INFO
        model_info = bot293.INFO + bot293.RULE
        opportunity_filters = ('<option value="cold33">33 冷门风险</option><option value="draw313">31.3 平局风险</option>'
                               '<option value="candidate">模拟候选</option><option value="valued">机会可计价</option>')
    dual = sum(bool(r["second"]) for r in rows)
    different = sum(r["notice"] == "首选不同" for r in rows)
    excluded = sum(r["comparison"] == "低赔未入选" for r in rows)
    swapped = sum(r["comparison"] == "只换顺序" for r in rows)
    replaced = sum(r["comparison"] == "改选高赔项" for r in rows)
    draw_first = sum(r["pick"] == "平局" for r in rows)
    draw_second = sum(r["second"] == "平局" for r in rows)
    moved = sum(r["draw_note"] == "平局优先" for r in rows)
    full = sum(r["quality"] == "双盘齐" for r in rows)
    five = sum(len(r["eu"]) == 5 for r in rows)
    six = sum(len(r["eu"]) >= 6 for r in rows)
    warnings = "".join(f"<p>{escape(v)}</p>" for v in issues)
    title = escape(header)
    bands = [band_columns(r) for r in rows]
    cards = "\n".join(card(i, r, b) for i, (r, b) in enumerate(zip(rows, bands)))
    extra_draws = sum(b[7] == "平局" and r["pick"] != "平局" for r, b in zip(rows, bands))
    over60 = sum(b[6] == "是" for b in bands)

    dual_note = ("<p>旧三模型对照中，29.3 为第一模型，双重匹配 Top30 为第二模型，纯初赔历史匹配为第三模型。三方一致仅比较三个首选。纯初赔取最近30场等权计票，前两项相差不超过3票且第二项至少9票时双选。场数按主胜、平局、客胜排列。"
                 "三项概率来自29代。Top30 得分不是概率。前两名分差除以总分不超过16%，强参考至少10场且次位占至少三分之一时双选。交叉一致指29.3首选等于Top30次选。三方一致不代表必胜，分歧由你判断。</p>" if "top30" in rows[0] else "")
    priority_order = '<option value="agree">★ 三方一致优先</option>' if "top30" in rows[0] else ""
    dual_filters = ('<option value="triple">★ 三方一致</option><option value="pair30">仅两方一致</option><option value="distinct30">三方各异</option><option value="incomplete30">三模型未齐</option><option value="dual30">Top30动态双选</option><option value="cross30">交叉一致</option><option value="split5">前两模型分歧</option><option value="agree5">前两模型一致</option><option value="missing5">Top30未覆盖</option>' if "top30" in rows[0] else "")
    def options(prefix, ranges):
        return "".join(
            f'<option value="{prefix}{i}">{escape(v)}</option>' for i, v in enumerate(ranges)
        )

    primary = ""
    if "balanced" in rows[0]:
        import final57
        primary = final57.html_summary(rows)
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>球探胜平负 · {title}</title><style>{CSS}</style></head>
<body><header><div class="over">球探胜平负　 /　赛前预测　·　{"正式首选 均衡版　·　对照 " if primary else "模型 "}{escape(str(rows[0]["model_version"]))}</div>
<h1>{title}</h1>{primary}<p>共 {count} 场　·　单选 {count - dual} 场　·　双选 {dual} 场　·　双盘齐全且首选不同于低赔项 {different} 场</p><p>首选平局 {draw_first} 场（含平局优先 {moved} 场）　·　次选平局 {draw_second} 场　·　合计含平局 {draw_first + draw_second} 场</p><p>{model_note}</p>{warnings}</header>
<main><div class="tools"><input id="q" type="search" placeholder="搜索赛事、球队或时间" aria-label="搜索赛事、球队或时间">
<select id="scope" aria-label="初盘覆盖"><option value="">全部数据</option><option value="ok">双盘齐全</option><option value="less">部分初盘</option><option value="five">恰好 5 家欧赔（{five} 场）</option><option value="six">至少 6 家欧赔（{six} 场）</option></select>
<select id="tag" aria-label="选项与分歧"><option value="">选项与分歧</option>{dual_filters}{opportunity_filters}<option value="withdraw">含平局的比赛</option><option value="move">平局优先</option><option value="drawsecond">平局次选</option><option value="single">只看单选</option><option value="dual">只看双选</option><option value="against">首选不同于低赔</option><option value="uncertain">同向但胜率未过半</option><option value="exclude">低赔未入选</option><option value="changed">选中结果有变化</option><option value="swap">双选只换顺序</option><option value="drop">热门下调</option><option value="form">战绩与低赔分歧</option></select>
<select id="pick" aria-label="按首选筛选"><option value="">全部首选</option><option>主胜</option><option>平局</option><option>客胜</option></select>
<select id="order" aria-label="排序">{priority_order}<option value="i">开赛时间</option><option value="peak">首选概率从高到低</option><option value="draw">平局概率从高到低</option><option value="risk">低赔项下调最多</option><option value="gap">前两项差距最大优先</option></select>
<select id="price" aria-label="低赔绝对值"><option value="">低赔绝对值</option>{options("px", PRICE_BANDS)}<option value="absent">无欧赔</option></select>
<select id="distance" aria-label="次低减最低"><option value="">次低减最低</option>{options("dx", DIST_BANDS)}<option value="absent">无欧赔</option></select>
<select id="trial" aria-label="分档对照"><option value="">分档对照</option><option value="over60">对照首选概率 ≥60%（{over60} 场）</option><option value="extradraw">试验新增首平（{extra_draws} 场）</option><option value="trialdraw">试验首选平局</option><option value="trialchange">试验首选有变化</option></select>
<button id="reset" type="button">重置</button></div>
<div class="explain"><b>至少 5 家有效欧赔 {five + six} 场</b>　恰好 5 家 {five} 场　双盘齐全 {full} 场　只有标出次选的比赛才是双选。</div>
<div class="explain"><b>双盘齐全的比赛中</b>　低赔未入选 {excluded} 场　保留低赔但改选高赔项 {replaced} 场　双选只换顺序 {swapped} 场</div>
<div class="explain">对照首选概率 ≥60% 共 {over60} 场。分档试验另有 {extra_draws} 场改选平局。试验结果单独列示，不加入正式选项。赔率差距为次低平均初赔减去最低平均初赔。</div>
<span id="visible" aria-live="polite"></span>
<section id="list">{cards}</section>
<footer>{dual_note}<strong>怎么看这份预测</strong>
<p>分档使用未显示舍入的平均初赔。分档试验在赔率接近时增加亚盘和战绩的影响，允许更多场次首选平局。右侧色块始终显示正式预测。60% 筛选只看模型给正式首选的概率。</p>
<p>“选中结果有变化”只比较同一场比赛。单选与最低平均初赔项比，双选与平均初赔最低的两项比。包括“低赔未入选”和“改选高赔项”。双选只换顺序时，选中的两项相同。同项数比较限双盘齐全的比赛。首选是否同向另按所有初赔最低项唯一的比赛统计。</p>
<p>低赔项取各公司初始欧赔算术平均值最低的一项。“首选不同”代表模型选了另一种结果。“热门下调”代表首选仍与低赔一致，但其概率比去水均值低至少 2.5 个百分点且纯战绩模型有分歧。战绩与低赔分歧只作解释。</p>
<p>双选只在初盘齐全且结果较接近时考虑。先按原规则确定双选名额，再按加入次选对覆盖的帮助排序，适当优先考虑平局。每次查询最多取场次的四分之一，向下取整，小批最多 1 场。单场查询也要达标。更换查询范围可能改变次选名额。首选不受名额限制。</p>
<p>主队列在前面。胜、平、负对应主胜、平局、客胜，按常规时间含补时计算。首选通常取概率最高项。{draw_info}{model_info}</p>
<p>在“选项与分歧”中选“含平局的比赛”，可同时查看首选平局和次选平局。若只看首选，在“全部首选”中选择“平局”。双选中可能用较接近的平局替换原第二项。</p>
<p>欧、亚分别指有效初赔与让球初盘的公司数。双盘齐全指至少 6 家欧赔及 3 家亚盘。{"固定五家 Bet365、立博、Interwetten、Pinnacle、William Hill 必须都有有效初赔。" if rows and rows[0].get("model_version") == "29.3" else "欧赔不足 5 家时不参与预测。"}亚盘不能替代这一门槛。水位按球探原值展示。</p>
<p>模型 {rows[0]["model_version"]} {timing} {rows[0]["trained"]}，预测生成于 {generated:%Y-%m-%d %H:%M:%S}（北京）。此页为赛前快照，赛程与已开盘公司可能变化。数据来自球探体育。</p></footer></main>
<script>{JS}</script></body></html>"""
    path.write_text(html, encoding="utf-8")
