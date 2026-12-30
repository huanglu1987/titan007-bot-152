"""Shared, self-contained recommendation dashboard for local reports and GitHub Pages."""

import csv
import json
from html import escape
from io import StringIO
from pathlib import Path


CSS = r"""
:root{font-family:"PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif;font-size:15px;color:#18343b;background:#edf3f2;font-variant-numeric:tabular-nums;--ink:#18343b;--muted:#52696d;--line:#d7e3e0;--green:#08745f;--gold:#92580b;--blue:#4559a3;--paper:#fff;--dark:#103d3a}
*{box-sizing:border-box}body{margin:0;line-height:1.5}button,input,select{font:inherit;color:inherit}button{cursor:pointer}button:focus-visible,input:focus-visible,select:focus-visible,summary:focus-visible,a:focus-visible{outline:3px solid #1a8e78;outline-offset:3px}button:disabled{opacity:.5;cursor:default}[hidden]{display:none!important}
a{color:#096f60;text-underline-offset:3px}h1,h2,h3,p{margin:0}h1{font-size:32px;line-height:1.18;letter-spacing:-.04em}h2{font-size:18px}h3{font-size:15px}small{font-size:12px}.muted{color:var(--muted)}.wrap{max-width:1160px;margin-inline:auto;padding-inline:24px}
.masthead{background:var(--dark);color:#fff;padding:26px 0 32px;border-bottom:4px solid #21a184}.mast-top{display:flex;justify-content:space-between;align-items:flex-start;gap:20px}.brand{font-size:13px;font-weight:650;color:#a8ded0;letter-spacing:.08em;margin-bottom:10px}.masthead h1{font-weight:750}.range{color:#d5e8e3;font-size:14px;line-height:1.6;margin-top:9px;overflow-wrap:anywhere}.source-badge{flex:none;max-width:100%;color:#d4ede2;border:1px solid #52867c;padding:7px 11px;border-radius:5px;font-size:12px}.date-controls{display:flex;align-items:center;flex-wrap:wrap;gap:8px;margin-top:19px}.date-controls label{color:#d3e6df;font-size:13px}.date-controls button,.date-controls input{border:1px solid #77a399;background:#204e49;color:#fff;border-radius:5px;padding:9px 11px;min-height:42px;max-width:100%}.date-controls button:hover{background:#2d635b}.date-controls input{color-scheme:dark;min-width:146px}.date-controls a{color:#d5ede5;font-size:13px;margin-left:5px}
main{padding-block:20px 48px}.previous{background:#fff;border:1px solid var(--line);border-radius:10px;margin-bottom:16px;padding:13px 16px}.previous-toggle{border:0;background:none;display:flex;align-items:center;justify-content:space-between;gap:12px;text-align:left;width:100%;padding:0;min-height:34px}.previous-toggle b{font-size:15px}.previous-toggle span{color:var(--muted);font-size:13px;text-align:right}.previous-data{border-top:1px solid var(--line);padding-top:9px;margin-top:9px}.previous-data p{font-size:13px;margin:5px 0;overflow-wrap:anywhere}.previous-noon{font-size:13px;line-height:1.6;margin:4px 0;
overflow-wrap:anywhere}.notice{background:#fff8e8;border-left:3px solid #b97d22;color:#704a13;padding:12px 14px;margin-bottom:16px;border-radius:5px;font-size:13px}.notice p+p{margin-top:5px}
.tier-nav{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px;margin-bottom:15px}.tier-button{padding:12px 14px 13px;text-align:left;background:#fff;border:1px solid var(--line);border-radius:9px;min-width:0;display:grid;grid-template-columns:1fr auto;align-items:center;gap:1px 6px;border-top:3px solid #91a5a2}.tier-button[data-tier="重点推荐"]{border-top-color:#13866e}.tier-button[data-tier="普通推荐"]{border-top-color:#596caa}.tier-button[data-tier="风险提示"]{border-top-color:#c08c37}.tier-button[aria-pressed="true"]{background:#e0f0e9;border-color:#26856e;color:#095b4c;box-shadow:inset 0 0 0 1px #26856e}.tier-button .metric{font-size:29px;line-height:1.1;font-weight:750;letter-spacing:-.035em}.tier-button .label{font-weight:700;font-size:14px}.tier-button .breakdown{grid-column:1/-1;font-size:12px;color:#52696d;min-height:18px;margin-top:4px;overflow-wrap:anywhere}
.controls{border:1px solid var(--line);background:#fff;border-radius:10px;padding:15px;margin-bottom:12px}.basic-filters{display:grid;grid-template-columns:minmax(220px,1.65fr) minmax(136px,1fr) minmax(132px,1fr) minmax(138px,1fr);gap:9px}.field{display:flex;flex-direction:column;gap:4px;min-width:0}.field>span{font-size:12px;font-weight:650;color:var(--muted)}input[type="search"],select{width:100%;min-height:44px;border:1px solid #bbcfc9;border-radius:6px;background:white;padding:8px 10px}select{overflow:hidden;text-overflow:ellipsis}input[type="search"]::placeholder{color:#788c88}.filter-row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-top:13px}.seg{display:flex;flex-wrap:wrap;gap:6px}.seg button,.text-btn,.action-btn{background:#fff;border:1px solid #c5d7d1;border-radius:6px;padding:8px 12px;min-height:40px;font-size:13px;white-space:nowrap}.seg button[aria-pressed="true"]{background:#0d725e;border-color:#0d725e;color:#fff;font-weight:650}.check{display:flex;align-items:center;gap:7px;font-size:13px;color:var(--ink);cursor:pointer;white-space:nowrap}.check input{width:18px;height:18px;accent-color:var(--green);margin:0}.filter-actions{display:flex;gap:7px;align-items:center;flex-wrap:wrap}.text-btn{background:#f0f6f3}.text-btn:hover,.action-btn:hover,.tier-button:hover{border-color:#0d725e}.advanced{padding-top:12px;margin-top:13px;border-top:1px solid var(--line);display:grid;grid-template-columns:repeat(4,minmax(120px,1fr));gap:9px}
.result-bar{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin:5px 1px 12px}.result-count{font-size:14px;font-weight:700}.result-count small{font-weight:400;color:var(--muted);margin-left:6px}.action-btn.primary{border-color:#16725f;color:#fff;background:#16725f}.toolbar{display:flex;gap:6px;flex-wrap:wrap}.result-bar .action-btn{min-height:38px;padding:7px 10px}.list{display:grid;gap:10px}.match{background:#fff;border:1px solid var(--line);border-left:4px solid #8fa9a2;border-radius:9px;overflow:hidden;min-width:0}.match[data-tier="重点推荐"]{border-left-color:#15876e}.match[data-tier="普通推荐"]{border-left-color:#6879ad}.match[data-tier="风险提示"]{border-left-color:#c49448}.match[open]{border-color:#88b7ac}.match summary{display:grid;grid-template-columns:90px minmax(170px,1.25fr) minmax(254px,1.42fr) minmax(172px,.88fr) 16px;align-items:center;gap:14px;padding:16px 18px;list-style:none;cursor:pointer}.match summary::-webkit-details-marker{display:none}.match summary:hover{background:#f7fbf9}.kick .date{display:block;font-size:12px;color:var(--muted)}.kick .clock{font-size:24px;font-weight:720;line-height:1.2;letter-spacing:-.04em}.fixture{min-width:0}.league{font-size:12px;color:var(--muted);line-height:1.3;overflow-wrap:anywhere}.teams{display:flex;flex-direction:column;gap:3px;margin-top:5px;font-size:16px;font-weight:700;line-height:1.24;overflow-wrap:anywhere}.team{display:flex;align-items:baseline;gap:6px}.home-away{flex:none;font-size:10px;font-weight:600;color:#60766f}.flags{display:flex;flex-wrap:wrap;gap:4px;margin-top:7px}.flag{display:inline-block;border:1px solid #d8e7e1;padding:2px 5px;border-radius:4px;font-size:11px;color:#4d6661;line-height:1.3}.flag.warn{color:#81520b;border-color:#efdfbc;background:#fff9ea}.flag.alt{color:#345c86;border-color:#d9e7f3;background:#f3f8fc}
.probabilities{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:5px}.prob{padding:7px 6px 6px;border:1px solid transparent;border-radius:6px;min-width:0;color:var(--ink)}.prob.chosen{border-color:#bad6cb;background:#f2f8f4}.prob-label{font-size:12px;font-weight:650;white-space:nowrap}.prob-value{display:block;font-size:22px;font-weight:720;line-height:1.25;letter-spacing:-.035em;white-space:nowrap}.prob-value span{font-size:.65em;font-weight:550}.prob-track{height:5px;border-radius:5px;overflow:hidden;background:#e3ebe8;display:block;margin-top:6px}.prob-fill{display:block;height:100%;border-radius:5px;background:var(--outcome)}.prob.home{--outcome:var(--green)}.prob.draw{--outcome:var(--gold)}.prob.away{--outcome:var(--blue)}.prob-label,.prob-value{color:var(--outcome)}.formal-mark{font-size:10px;color:#43675f;margin-left:3px}
.recommendation{min-width:0;padding-left:12px;border-left:1px solid #e0eae6}.grade-line{display:flex;align-items:center;gap:5px;flex-wrap:wrap;font-size:12px;color:var(--muted);line-height:1.35}.grade-name{font-weight:700;color:var(--tier-color,#52696d)}.match[data-tier="重点推荐"]{--tier-color:#09715d}.match[data-tier="普通推荐"]{--tier-color:#495e9e}.match[data-tier="风险提示"]{--tier-color:#95600e}.selection{font-size:18px;font-weight:760;line-height:1.25;margin-top:6px;overflow-wrap:anywhere;color:var(--ink)}.selection.abstain{font-size:16px;color:#677971;font-weight:650}.first-line{font-size:12px;color:var(--muted);margin-top:5px}.coverage{font-size:12px;color:#185e50;margin-top:3px;font-weight:600}.reason{margin-top:4px;font-size:11px;color:#6b7f79;overflow-wrap:anywhere;line-height:1.4}.chev{justify-self:end;font-size:19px;color:#527970;transition:transform .15s}.match[open] .chev{transform:rotate(90deg)}
.match-body{border-top:1px solid var(--line);padding:16px 19px 21px;background:#f9fbfa}.detail-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}.detail-panel{min-width:0;border:1px solid #dce8e3;background:#fff;border-radius:7px;padding:12px}.detail-panel.wide{grid-column:1/-1}.detail-panel h3{font-size:14px;margin-bottom:8px;color:#24554b}.detail-panel p{margin:5px 0;font-size:13px;overflow-wrap:anywhere}.detail-panel .table-scroll{overflow-x:auto}.detail-panel table{border-collapse:collapse;width:100%;font-size:12px;min-width:0}.detail-panel th,.detail-panel td{border-bottom:1px solid #e3ece8;padding:7px 5px;text-align:right;white-space:nowrap}.detail-panel tr:last-child td{border-bottom:none}.detail-panel th:first-child,.detail-panel td:first-child{text-align:left}.detail-panel th{font-weight:650;background:#f1f6f3;color:var(--muted)}.detail-panel a{display:inline-block;margin-right:14px;margin-block:3px;font-size:13px}.detail-panel .subtle{color:var(--muted);font-size:12px}.empty{border:1px dashed #b6c9c3;border-radius:9px;background:#fff;color:var(--muted);padding:34px 16px;text-align:center}.empty strong{color:var(--ink)}.status-line{min-height:22px;font-size:13px;color:#3f6c60;margin:5px 0 10px;overflow-wrap:anywhere}.status-line.error{color:#9b481c}.foot{margin:20px 0 0;font-size:12px;color:#52696d}.foot p+p{margin-top:5px}.copy-fallback{width:100%;min-height:115px;padding:12px;margin-bottom:15px;border:1px solid var(--line);resize:vertical;font-size:13px}
@media(max-width:930px){.wrap{padding-inline:15px}.match summary{grid-template-columns:76px minmax(130px,1fr) minmax(215px,1.25fr) minmax(135px,.8fr) 12px;gap:9px;padding:13px 12px}.prob-value{font-size:19px}.recommendation{padding-left:8px}.selection{font-size:16px}.kick .clock{font-size:20px}.masthead{padding:22px 0 26px}.basic-filters{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:650px){:root{font-size:14px}.wrap{padding-inline:12px}.masthead{padding:20px 0 22px}.mast-top{gap:7px;align-items:flex-start}.brand{font-size:12px;margin-bottom:7px}h1{font-size:28px}.source-badge{font-size:11px;padding:5px 7px;max-width:110px;text-align:center}.range{font-size:13px}.date-controls{gap:6px;margin-top:13px}.date-controls button,.date-controls input{padding:8px 9px;min-height:40px;font-size:13px}.tier-nav{grid-template-columns:repeat(2,minmax(0,1fr));gap:7px;margin-bottom:12px}.tier-button{padding:9px 11px}.tier-button .metric{font-size:25px}.tier-button .breakdown{font-size:11px}.controls{padding:11px}.basic-filters{gap:7px}.field>span{font-size:11px}input[type="search"],select{font-size:14px;padding:7px 8px;min-height:42px}.filter-row{margin-top:11px;gap:9px}.seg{gap:4px}.seg button{padding:7px 10px;min-height:37px;font-size:12px}.advanced{grid-template-columns:repeat(2,minmax(0,1fr))}.result-bar{gap:7px;align-items:flex-start}.toolbar{gap:5px}.result-bar .action-btn{font-size:12px;padding:7px 9px}.match summary{grid-template-columns:60px minmax(0,1fr) 14px;gap:10px 9px;padding:13px 11px}.kick{grid-column:1;grid-row:1;align-self:start}.kick .clock{font-size:20px}.fixture{grid-column:2;grid-row:1}.teams{font-size:15px;gap:4px}.chev{grid-column:3;grid-row:1;align-self:center}.probabilities{grid-column:1/-1;grid-row:2;gap:7px;border-top:1px solid #e6eeea;padding-top:8px}.prob{padding:6px 8px}.prob-value{font-size:24px}.recommendation{grid-column:1/-1;grid-row:3;display:grid;grid-template-columns:minmax(0,1fr) auto;gap:2px 9px;border-left:0;border-top:1px solid #e6eeea;padding:9px 2px 1px;align-items:center}.grade-line{grid-column:1;grid-row:1}.selection{grid-column:1;grid-row:2;margin-top:1px;font-size:19px}.first-line{grid-column:2;grid-row:1;margin:0;text-align:right;font-size:12px}.coverage{grid-column:2;grid-row:2;margin:0;text-align:right}.reason{grid-column:1/-1;grid-row:3;margin-top:2px}.detail-grid{grid-template-columns:1fr;gap:9px}.match-body{padding:11px}.detail-panel{padding:10px}.previous{padding:10px 12px}.previous-toggle span{font-size:11px}.status-line{font-size:12px}main{padding-block:14px 28px}}
@media(max-width:360px){.wrap{padding-inline:8px}.basic-filters{grid-template-columns:1fr 1fr}.seg button{padding:7px 7px}.prob-value{font-size:21px}.prob{padding:6px}.source-badge{max-width:90px}.match summary{padding:11px 9px}.tier-button{padding:8px}.tier-button .metric{font-size:22px}}
.metric-part+.metric-part::before{content:' · '}
@media(max-width:650px){.tier-nav{grid-template-columns:repeat(4,minmax(0,1fr));gap:5px}.tier-button{display:flex;flex-direction:column;align-items:flex-start;padding:8px 6px;gap:3px}.tier-button .label{font-size:12px;white-space:nowrap}.tier-button .metric{font-size:24px;line-height:1.16}.tier-button .breakdown{font-size:10px;line-height:1.35;margin-top:0}.metric-part{display:block;white-space:nowrap}.metric-part+.metric-part::before{content:none}.tier-button[data-tier=""] .breakdown{display:none}.masthead{padding:15px 0 18px}.brand{margin-bottom:6px}}
.back-filters{position:fixed;z-index:2;right:max(16px,env(safe-area-inset-right));bottom:max(18px,env(safe-area-inset-bottom));border:1px solid #0a6556;color:white;background:#0a6556;padding:10px 14px;border-radius:7px;font-size:13px;box-shadow:0 2px 10px #27413938}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{scroll-behavior:auto!important;transition:none!important}}
.slip{background:white;border:1px solid var(--line);padding:9px;border-radius:8px;margin:9px 0;display:block;cursor:pointer}
.slip input{vertical-align:middle;accent-color:var(--green);width:17px;height:17px;margin:0 7px 0 0}
.slip:has(:checked){background:#e3f5ec;border-color:var(--green)}
.slip-grid{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:4px;margin-top:6px;text-align:center;font-variant-numeric:tabular-nums}
.slip-grid b{background:#f3f5f6;border-radius:4px;font-size:14px;padding:3px 0}
.slip-grid small{font-size:11px;display:block;font-weight:400;color:#546570}
.slip-grid .multi{background:#ffedcb;color:#7b3705}
.slip-grid .blank{color:#879398;background:transparent}
.lottery-plan{background:#f5f8f6;padding:12px;margin:12px 0;border-radius:8px}.lottery-plan summary{cursor:pointer;font-weight:650;padding:8px 0}.lottery-plan pre{font:14px/1.65 ui-monospace,monospace;overflow:auto;max-height:360px;letter-spacing:.06em}.lottery-plan button{padding:6px 10px;color:var(--green);border:1px solid var(--line);background:white;border-radius:6px;cursor:pointer}.lottery-plan .slots{font-variant-numeric:tabular-nums;white-space:normal}
.lottery-section{background:#fff;border:1px solid var(--line);border-radius:10px;padding:16px;margin-bottom:16px}.lottery-section h2{margin-bottom:10px;color:var(--green)}.lottery-issue+ .lottery-issue{border-top:1px solid var(--line);margin-top:12px;padding-top:12px}.lottery-issue h3{font-size:16px;margin-bottom:6px}.lottery-issue p{margin:5px 0;overflow-wrap:anywhere;font-size:13px}.lottery-budget{font-weight:750;color:var(--green)}.lottery-section .table-scroll{overflow-x:auto;margin:8px 0}.lottery-section table{border-collapse:collapse;width:100%;font-size:13px}.lottery-section th,.lottery-section td{white-space:nowrap;padding:7px 6px;border-bottom:1px solid var(--line);text-align:right}.lottery-section th{background:#f1f6f3;color:var(--muted)}.lottery-section th:nth-child(2),.lottery-section td:nth-child(2){text-align:left}.lottery-section td:nth-child(3){font-weight:750;color:var(--green)}
"""


SHELL = r"""
<header class="masthead"><div class="wrap">
 <div class="mast-top"><div><div class="brand">球探胜平负 · 均衡版 正式首选</div><h1>比赛推荐</h1><p id="range" class="range">__RANGE__</p></div><span id="source" class="source-badge">__SOURCE__</span></div>
 <div id="date-controls" class="date-controls" hidden><label for="report-day">午报日期</label><input id="report-day" type="date" aria-label="午报日期"><button id="load-date" type="button">查看</button><button id="load-latest" type="button">最新午报</button><a id="raw-report" target="_blank" rel="noopener noreferrer" hidden>原始归档</a></div>
</div></header>
<main class="wrap">
 <section id="previous" class="previous" hidden><button id="previous-toggle" class="previous-toggle" aria-expanded="false" aria-controls="previous-data" type="button"><b>昨日准确率</b><span id="previous-short">展开统计 ＋</span></button><div id="previous-data" class="previous-data" hidden></div></section>
 <div id="notices" class="notice" hidden></div>
 <section id="lottery14" class="lottery-section" hidden></section>
 <div id="load-state" class="status-line" role="status" aria-live="polite"></div>
 <section id="dash-tools" hidden>
  <nav id="tier-nav" class="tier-nav" aria-label="推荐等级"></nav>
  <section class="controls" aria-label="筛选比赛">
   <div class="basic-filters">
    <label class="field"><span>搜索</span><input id="q" type="search" placeholder="球队、赛事、时间" autocomplete="off"></label>
    <label class="field"><span>赛事</span><select id="league"><option value="">全部赛事</option></select></label>
    <label class="field"><span>推荐包含</span><select id="outcome"><option value="">全部结果</option><option>主胜</option><option>平局</option><option>客胜</option></select></label>
    <label class="field"><span>排序</span><select id="sort"><option value="tier">等级优先 · 开赛时间</option><option value="time">开赛时间</option><option value="first">首选概率从高到低</option><option value="draw">平局概率从高到低</option><option value="cover">推荐合计概率从高到低</option></select></label>
   </div>
   <div class="filter-row"><div class="seg" id="mode-nav" aria-label="推荐方式"><button type="button" data-mode="" aria-pressed="true">全部</button><button type="button" data-mode="单选" aria-pressed="false">单选</button><button type="button" data-mode="双选" aria-pressed="false">双选</button><button type="button" data-mode="暂不推荐" aria-pressed="false">暂不推荐</button></div><div class="filter-actions"><label class="check"><input id="upcoming" type="checkbox">仅未开赛</label><button id="advanced-btn" class="text-btn" type="button" aria-expanded="false" aria-controls="advanced">更多筛选</button><button id="reset" class="text-btn" type="button">重置</button></div></div>
   <div id="advanced" class="advanced" hidden>
    <label class="field"><span>正式首选</span><select id="first"><option value="">全部首选</option><option>主胜</option><option>平局</option><option>客胜</option></select></label>
    <label class="field"><span>低赔关系</span><select id="favorite"><option value="">不限</option><option value="against">首选与低赔不同</option><option value="same">首选与低赔相同</option><option value="unknown">无唯一低赔球队</option></select></label>
    <label class="field"><span>专项风险</span><select id="risk"><option value="">全部</option><option value="cold">33 冷门风险</option><option value="draw">31.3 平局风险</option></select></label>
    <label class="field"><span>三模型对照</span><select id="agreement"><option value="">全部</option><option>三方一致</option><option>两方一致</option><option>三方各异</option><option value="未齐">模型未齐</option></select></label>
    <label class="field"><span>最低初赔档</span><select id="price"><option value="">全部赔率档</option></select></label>
    <label class="field"><span>赔率差距档</span><select id="distance"><option value="">全部差距档</option></select></label>
    <label class="field"><span>初盘覆盖</span><select id="odds"><option value="">全部</option><option value="full">双盘齐全</option><option value="five">恰好 5 家欧赔</option><option value="six">至少 6 家欧赔</option></select></label>
    <label class="field"><span>机会模型</span><select id="simulation"><option value="">全部</option><option value="candidate">模拟候选</option></select></label>
   </div>
  </section>
  <div class="result-bar"><div id="result-count" class="result-count" role="status" aria-live="polite"></div><div class="toolbar"><button id="copy" class="action-btn" type="button">复制筛选结果</button><button id="export" class="action-btn primary" type="button">导出筛选 CSV</button><button id="original" class="action-btn" type="button">完整 CSV</button></div></div>
  <div id="action-status" class="status-line" role="status" aria-live="polite" hidden></div><textarea id="copy-fallback" class="copy-fallback" readonly aria-label="可手动复制的结果" hidden></textarea>
 </section>
 <section id="list" class="list" aria-label="比赛推荐列表">__FALLBACK__</section>
 <div id="empty" class="empty" hidden></div>
 <noscript><p class="notice">浏览器未启用脚本，可查看本机报告的静态比赛列表。交互筛选需要 JavaScript。</p></noscript>
 <footer class="foot"><p>均衡版概率为赛前模型输出。◆ 表示正式首选与概率最高项不同。双选合计是相应模型的两项概率之和，分歧45及调换45另列专项概率。风险组的暂不推荐保留原首选供复盘。</p><p>三模型对照及专项风险可展开逐场查看。历史票数与得分按主胜、平局、客胜排列。时间均为北京时间，未开赛筛选按存档的计划开赛时间计算。</p></footer>
</main>
<button id="back-filters" class="back-filters" type="button" hidden>返回筛选 ↑</button>
"""


JS = r"""
'use strict';
const $=id=>document.getElementById(id);
const outcomes=['主胜','平局','客胜'], levels=['重点推荐','普通推荐','风险提示'];
const f={first:'均衡版首选',tier:'推荐等级',action:'分级建议',reason:'筛选说明',at:'开赛时间(北京)',league:'赛事',home:'主队',away:'客队',sid:'比赛ID'};
const probFields=outcomes.map(x=>'均衡版'+x+'概率');
const csvBase='https://raw.githubusercontent.com/huanglu1987/titan007-bot-152/reports/';
const apiBase='https://api.github.com/repos/huanglu1987/titan007-bot-152/contents/';
const gitBase='https://github.com/huanglu1987/titan007-bot-152/tree/reports/';
const context=JSON.parse($('dashboard-context').textContent);
const state={records:[],visible:[],tier:'',mode:'',csv:'',filename:'比赛预测.csv',request:0};
const controls=['q','league','outcome','sort','upcoming','first','favorite','risk','agreement','price','distance','odds','simulation'];

function elem(tag,cls='',text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e;}
function put(parent,tag,cls,text){const e=elem(tag,cls,text);parent.append(e);return e;}
function val(row,key){return row[key]||'';}
function safeLink(href){try{const url=new URL(href);return ['https:','http:'].includes(url.protocol)?url.href:'';}catch{return '';}}
function pct(n){return (n/10).toFixed(1)+'%';}

// Parse quoted CSV fields, including embedded commas, line breaks and escaped quotes.
function parseCsv(input){
 const s=input.replace(/^\uFEFF/,'');
 let field='',row=[],records=[],quoted=false;
 function endRow(){
  row.push(field);
  if(row.some(v=>v!==''))records.push(row);
  field='';row=[];
 }
 for(let i=0;i<s.length;i++){
  const c=s[i];
  if(quoted){
   if(c==='"'&&s[i+1]==='"'){field+='"';i++;}
   else if(c==='"')quoted=false;
   else field+=c;
  }else if(c==='"'&&field==='')quoted=true;
  else if(c===','){row.push(field);field='';}
  else if(c==='\n'||c==='\r'){
   if(c==='\r'&&s[i+1]==='\n')i++;
   endRow();
  }else field+=c;
 }
 if(quoted)throw new Error('CSV 引号没有闭合');
 if(row.length||field)endRow();
 if(!records.length)return [];
 const names=records.shift();
 if(new Set(names).size!==names.length)throw new Error('CSV 存在重复字段');
 return records.map((r,i)=>{
  if(r.length!==names.length)throw new Error('第 '+(i+2)+' 行字段数不符');
  return Object.fromEntries(names.map((k,j)=>[k,r[j]]));
 });
}

function normalize(rows){
 const seen=new Set();return rows.map((row,i)=>{
  const id=val(row,f.sid),pick=val(row,f.first),tier=val(row,f.tier),action=val(row,f.action);
  const texts=probFields.map(k=>val(row,k));
  if(!/^\d+$/.test(id)||seen.has(id)||!outcomes.includes(pick)||!levels.includes(tier)||
     !texts.every(v=>/^\d{1,3}\.\d%$/.test(v)))throw new Error('第 '+(i+1)+' 场缺少可核验的正式分级或融合概率');
  seen.add(id);
  const probs=texts.map(v=>Math.round(parseFloat(v)*10));
  const choices=action==='暂不推荐'?[]:action.split('＋');
  const invalidProbabilities=probs.some(v=>v<0||v>1000)||probs.reduce((a,b)=>a+b,0)!==1000;
  const special=val(row,'分歧45版本')==='分级额度保护45'&&val(row,'分歧45状态')==='已应用';
  const swapped=val(row,'调换45版本')==='中等范围等额双选调换版'&&val(row,'调换45状态')==='已调换';
  const reverse=special&&val(row,f.reason).includes('Top30反向双选')&&val(row,'首选')===pick&&val(row,'纯初赔首选')===pick&&choices.length===2&&choices.includes(val(row,'双重匹配Top30首选'))&&choices.includes(val(row,'Top30次选'))&&!choices.includes(pick)&&parseFloat(val(row,'分歧45反向优势'))>=.0499999&&parseInt(val(row,'分歧45反向支持数'),10)>=2;
  const specialist=(special||swapped)?outcomes.map(k=>Math.round(parseFloat(val(row,(swapped?'调换45':'分歧45')+k+'概率'))*1000)):null;
  const invalidChoices=choices.length>2||new Set(choices).size!==choices.length||choices.some(v=>!outcomes.includes(v))||
                       (choices.length&&!choices.includes(pick)&&!reverse)||(!choices.length&&tier!=='风险提示');
  if(invalidProbabilities||invalidChoices||((special||swapped)&&(!specialist.every(v=>Number.isFinite(v)&&v>=0&&v<=1000)||Math.abs(specialist.reduce((a,b)=>a+b,0)-1000)>1)))throw new Error('比赛 '+id+' 的建议或概率异常');
  const at=val(row,f.at),stamp=Date.parse(at.replace(' ','T')+'+08:00');
  if(!Number.isFinite(stamp))throw new Error('比赛 '+id+' 的开赛时间无效');
  const fav=val(row,'最低平均初赔项'),relation=['主胜','客胜'].includes(fav)?(fav===pick?'same':'against'):'unknown';
  const mode=choices.length===2?'双选':choices.length===1?'单选':'暂不推荐';
  const cover=choices.length?choices.reduce((n,x)=>n+(specialist||probs)[outcomes.indexOf(x)],0):-1;
  return {row,id,pick,tier,action,choices,mode,probs,texts,cover,at,stamp,special,swapped,specialist,reverse,
   league:val(row,f.league),home:val(row,f.home),away:val(row,f.away),reason:val(row,f.reason),fav,relation,index:i,
   firstProb:probs[outcomes.indexOf(pick)],draw:probs[1],mark:pick!==val(row,'均衡版概率最高项'),
   cold:val(row,'冷门风险')==='是',drawRisk:val(row,'平局风险')==='是',agreement:val(row,'三模型对照'),
   key:[row[f.league],row[f.home],row[f.away],at].join(' ').toLocaleLowerCase()};
 });
}

function badge(host,text,cls=''){put(host,'span','flag'+(cls?' '+cls:''),text);}
function buildCard(r){
 const card=elem('details','match');card.dataset.id=r.id;card.dataset.tier=r.tier;card.dataset.mode=r.mode;card.dataset.action=r.action;card.dataset.primary=r.pick;card.dataset.probs=r.texts.join('|');
 const head=put(card,'summary');const kick=put(head,'div','kick');put(kick,'span','date',r.at.slice(5,10));put(kick,'div','clock',r.at.slice(11,16));
 const fixture=put(head,'div','fixture');put(fixture,'div','league',r.league+(val(r.row,'中立场')==='是'?' · 中立场':''));
 const teams=put(fixture,'div','teams');for(const [label,name] of [['主',r.home],['客',r.away]]){const line=put(teams,'div','team');put(line,'span','home-away',label);put(line,'span','',name);}
 const flags=put(fixture,'div','flags');if(r.relation==='against')badge(flags,'反向低赔','alt');if(r.cold)badge(flags,'冷门风险','warn');if(r.drawRisk)badge(flags,'平局风险','warn');if(r.special)badge(flags,r.reverse?'分歧45反向双选':'分歧45','alt');if(r.swapped)badge(flags,'调换45 · '+val(r.row,'调换45调整'),'alt');if(r.agreement==='三方一致')badge(flags,'对照三方一致','alt');if(!flags.childElementCount)flags.remove();
 const bars=put(head,'div','probabilities');r.probs.forEach((p,i)=>{const part=put(bars,'div','prob '+['home','draw','away'][i]+(r.choices.includes(outcomes[i])?' chosen':''));const label=put(part,'div','prob-label',outcomes[i]);if(r.pick===outcomes[i])put(label,'span','formal-mark',r.mark?'◆':'首');const value=put(part,'b','prob-value',(p/10).toFixed(1));put(value,'span','','%');const track=put(part,'span','prob-track');const fill=put(track,'span','prob-fill');fill.style.width=(p/10)+'%';});
 const rec=put(head,'div','recommendation');const grade=put(rec,'div','grade-line');put(grade,'span','grade-name',r.tier);if(r.mode!=='暂不推荐')put(grade,'span','','· '+r.mode);put(rec,'div','selection'+(r.mode==='暂不推荐'?' abstain':''),r.action);put(rec,'div','first-line','首选 '+r.pick+(r.mark?' ◆':''));if(r.mode==='双选')put(rec,'div','coverage',((r.special||r.swapped)?'专项合计 ':'合计 ')+pct(r.cover));put(rec,'div','reason',r.reason);if(r.swapped)put(rec,'div','reason','原建议 '+val(r.row,'调换45原建议'));put(head,'span','chev','›').setAttribute('aria-hidden','true');
 const body=put(card,'div','match-body');card.addEventListener('toggle',()=>{if(card.open&&!body.childElementCount)buildDetails(body,r);});r.node=card;return card;
}

function panel(parent,title,wide=false){const x=put(parent,'section','detail-panel'+(wide?' wide':''));put(x,'h3','',title);return x;}
function detailText(parent,label,value){if(value)put(parent,'p','',label+'　'+value);}
function table(parent,headers,rows){
 if(!rows.length)return;const wrap=put(parent,'div','table-scroll'),t=put(wrap,'table'),head=put(put(t,'thead'),'tr');headers.forEach(v=>put(head,'th','',v));const body=put(t,'tbody');for(const data of rows){const tr=put(body,'tr');data.forEach(v=>put(tr,'td','',v||'—'));}
}
function quoteRows(row,suffixes){const tail='·'+suffixes[0];return Object.keys(row).filter(k=>k.endsWith(tail)&&val(row,k)).map(k=>{const name=k.slice(0,-tail.length);return [name,...suffixes.map(s=>val(row,name+'·'+s))];});}

function buildDetails(body,r){
 const row=r.row,g=put(body,'div','detail-grid');const a=panel(g,'分级与低赔');
 detailText(a,'正式首选',r.pick+(r.mark?' ◆':''));detailText(a,'分级建议',r.action+' · '+r.reason);detailText(a,'最低平均初赔',(r.fav||'—')+' '+val(row,'最低平均初赔'));detailText(a,'低赔绝对值档',val(row,'低赔绝对值档'));detailText(a,'与次低赔差距',val(row,'次低减最低'));detailText(a,'初盘覆盖',val(row,'初盘覆盖')+' · 欧赔 '+val(row,'欧赔家数')+' 家 · 亚盘 '+val(row,'亚盘家数')+' 家');
 const b=panel(g,'专项风险与模拟机会');detailText(b,'33 冷门风险',r.cold?(val(row,'冷门方向')+' '+val(row,'33冷门概率')):(val(row,'冷门风险')||'—'));detailText(b,'31.3 平局风险',r.drawRisk?('平局 '+val(row,'31.3平局概率')):(val(row,'平局风险')||'—'));detailText(b,'15.2 模拟机会',val(row,'机会判断'));detailText(b,'模拟方向/报价',val(row,'模拟方向')?(val(row,'模拟方向')+' / '+val(row,'模拟报价')+' · '+val(row,'模拟投入单位')+' 单位'):'');detailText(b,'机会报价时间',val(row,'机会报价采集时间'));
 const c=panel(g,'三模型对照',true);
 table(c,['模型','首选','次选','主/平/客'],[['29.3',val(row,'首选'),val(row,'次选'),[row['主胜'],row['平局'],row['客胜']].join(' / ')],['双重匹配 Top30',val(row,'双重匹配Top30首选'),val(row,'Top30次选'),val(row,'Top30全部胜平负')],['纯初赔历史匹配',val(row,'纯初赔首选'),val(row,'纯初赔次选'),val(row,'纯初赔30胜平负')]]);
 detailText(c,'三方首选关系',r.agreement);detailText(c,'Top30 综合得分',val(row,'Top30综合得分'));detailText(c,'基础5场 / 强参考',val(row,'历史Top5胜平负')+' / '+val(row,'Top30强参考胜平负'));detailText(c,'Top30 与 29.3 关系',val(row,'Top30方向关系'));detailText(c,'纯初赔历史库',val(row,'纯初赔库场数')?val(row,'纯初赔库场数')+' 场 · '+val(row,'纯初赔库来源'):'');detailText(c,'Top30 匹配库',val(row,'匹配库场数')?val(row,'匹配库场数')+' 场 · '+val(row,'匹配库来源'):'');detailText(c,'纯初赔相似场次编号',val(row,'纯初赔30编号'));put(c,'p','subtle','29.3 概率和历史匹配票数、得分独立列示。');
 const d=panel(g,'概率与市场估计',true);const pairs=[['均衡版',...r.texts],...((r.special||r.swapped)?[[r.swapped?'调换45专项':'分歧45专项',...r.specialist.map(pct)]]:[]),['29.3',row['主胜'],row['平局'],row['客胜']],['去水欧赔',...outcomes.map(k=>row['去水欧赔'+k])],['纯战绩',...outcomes.map(k=>row['纯战绩'+k])],['不用欧赔',...outcomes.map(k=>row['不用欧赔'+k])],['十一代对照',...outcomes.map(k=>row['十一代'+k])]];
 table(d,['来源',...outcomes],pairs.filter(p=>p.slice(1).some(Boolean)));detailText(d,'主/平/客平均初赔',outcomes.map(k=>val(row,k+'平均初赔')||'—').join(' / '));detailText(d,'29.3 低赔球队不胜/输球',val(row,'低赔球队不胜概率')?val(row,'低赔球队不胜概率')+' / '+val(row,'低赔球队输球概率'):'');
 const eu=panel(g,'胜平负初赔',true);const euro=quoteRows(row,['胜','平','负','最早明细时间']);table(eu,['公司','主胜','平局','客胜','最早时间'],euro);if(!euro.length)put(eu,'p','muted','无可展示初赔。');
 const ah=panel(g,'初始让球盘');const asian=quoteRows(row,['主水','让球(正主让)','客水']);table(ah,['公司','主水','让球（正为主让）','客水'],asian);if(!asian.length)put(ah,'p','muted','无有效亚盘数据。');
 const ou=panel(g,'初始大小球');const totals=quoteRows(row,['大球水位','进球数','小球水位']);table(ou,['公司','大球水位','球数','小球水位'],totals);if(!totals.length)put(ou,'p','muted','无有效大小球数据。');
 const src=panel(g,'采集时间与来源',true);detailText(src,'赛前预测时间',val(row,'预测时间(北京)'));detailText(src,'欧赔采集',val(row,'欧赔采集时间'));detailText(src,'亚盘采集',val(row,'亚盘采集时间'));detailText(src,'采集说明',val(row,'抓取说明'));for(const k of ['赛程页','欧赔页','亚洲初盘页']){const href=safeLink(val(row,k));if(href){const a=put(src,'a','',k);a.href=href;a.target='_blank';a.rel='noopener noreferrer';}}
}

function menu(id,values,sort=false){const select=$(id);select.options.length=1;const array=[...new Set(values.filter(Boolean))];if(sort)array.sort((a,b)=>a.localeCompare(b,'zh-CN'));for(const name of array)select.add(new Option(name,name));}
function groupMetrics(records){const n=records.length,single=records.filter(r=>r.mode==='单选').length,double=records.filter(r=>r.mode==='双选').length;return {n,single,double,hold:n-single-double};}
function initTiers(){
 const nav=$('tier-nav');nav.replaceChildren();
 for(const level of ['',...levels]){
  const rows=level?state.records.filter(r=>r.tier===level):state.records;
  const v=groupMetrics(rows),button=put(nav,'button','tier-button');
  button.type='button';button.dataset.tier=level;
  button.setAttribute('aria-pressed',String(state.tier===level));
  put(button,'span','label',level||'全部比赛');put(button,'strong','metric',String(v.n));
  const breakdown=put(button,'span','breakdown');
  if(level!=='风险提示'||v.single)put(breakdown,'span','metric-part','单选 '+v.single);
  put(breakdown,'span','metric-part','双选 '+v.double);
  if(!level||level==='风险提示')put(breakdown,'span','metric-part','暂不推荐 '+v.hold);
  button.addEventListener('click',()=>{state.tier=level;update();});
 }
}
function reset(){state.tier='';state.mode='';for(const id of controls){const e=$(id);if(e.type==='checkbox')e.checked=false;else if(e.tagName==='SELECT')e.selectedIndex=0;else e.value='';}update();}
function filterRecord(r){
 const q=$('q').value.trim().toLocaleLowerCase().split(/\s+/).filter(Boolean);
 if(!q.every(x=>r.key.includes(x)))return false;
 if((state.tier&&r.tier!==state.tier)||(state.mode&&r.mode!==state.mode))return false;
 if($('outcome').value&&!r.choices.includes($('outcome').value))return false;
 if($('upcoming').checked&&r.stamp<=Date.now())return false;
 const fields=[['league',r.league],['first',r.pick],['favorite',r.relation],['agreement',r.agreement],
               ['price',val(r.row,'低赔绝对值档')],['distance',val(r.row,'赔率差距档')]];
 if(fields.some(([id,value])=>$(id).value&&$(id).value!==value))return false;
 const risk=$('risk').value,odds=$('odds').value,n=Number(val(r.row,'欧赔家数'));
 if((risk==='cold'&&!r.cold)||(risk==='draw'&&!r.drawRisk))return false;
 if((odds==='full'&&val(r.row,'初盘覆盖')!=='双盘齐')||(odds==='five'&&n!==5)||(odds==='six'&&n<6)||($('simulation').value&&!val(r.row,'模拟方向')))return false;
 return true;
}
function order(a,b){
 const k=$('sort').value;
 let priority=0;
 if(k==='tier')priority=levels.indexOf(a.tier)-levels.indexOf(b.tier);
 else if(k==='first')priority=b.firstProb-a.firstProb;
 else if(k==='draw')priority=b.draw-a.draw;
 else if(k==='cover')priority=b.cover-a.cover;
 return priority||a.stamp-b.stamp||a.index-b.index;
}
function update(){
 actionStatus('');$('copy-fallback').hidden=true;
 const records=state.records.filter(filterRecord).sort(order);state.visible=records;$('list').replaceChildren(...records.map(r=>r.node));
 for(const button of $('tier-nav').querySelectorAll('button'))button.setAttribute('aria-pressed',String(button.dataset.tier===state.tier));for(const button of $('mode-nav').querySelectorAll('button'))button.setAttribute('aria-pressed',String(button.dataset.mode===state.mode));
 const v=groupMetrics(records),result=$('result-count');result.replaceChildren(document.createTextNode('显示 '+v.n+' / '+state.records.length+' 场'),elem('small','','单选 '+v.single+' · 双选 '+v.double+' · 暂不推荐 '+v.hold));
 const empty=$('empty');empty.hidden=records.length!==0;empty.textContent='当前筛选没有符合条件的比赛。可重置或调整筛选。';$('copy').disabled=$('export').disabled=records.length===0;
 refreshBack();
}
function loadRecords(records,raw,filename){
 state.records=records;state.csv=raw;state.filename=filename;for(const r of state.records)buildCard(r);
 menu('league',state.records.map(r=>r.league),true);menu('price',state.records.map(r=>val(r.row,'低赔绝对值档')),true);menu('distance',state.records.map(r=>val(r.row,'赔率差距档')),true);initTiers();$('dash-tools').hidden=false;reset();
}

function optionalPanel(button,body){const open=button.getAttribute('aria-expanded')!=='true';button.setAttribute('aria-expanded',String(open));body.hidden=!open;return open;}
function previousLines(lines){const p=$('previous'),body=$('previous-data');body.replaceChildren();p.hidden=!lines.length;if(!lines.length)return;for(const line of lines)put(body,'p','',line);const key=lines.find(l=>l.includes('均衡版 正式首选'))||lines[0];$('previous-short').dataset.label=key;$('previous-short').textContent=key+'　＋';$('previous-toggle').setAttribute('aria-expanded','false');body.hidden=true;}
function notices(lines){const e=$('notices');e.replaceChildren();for(const line of lines.filter(Boolean))put(e,'p','',line);e.hidden=!e.childElementCount;}
function showMerged(card,issue,game,label){
 const rows=issue.merged?.[game];
 if(!rows?.length)return;
 const slots=issue.plans[game].numbers;
 const five=issue.plans[game].format==='five-v1',unit=five?'张':'行';
 const numbers=Array.from({length:14},(_,i)=>i+1);
 const padded=n=>String(n).padStart(2,'0');
 const single=rows.filter(r=>r.count===1).length;
 const detail=put(card,'details');
 detail.open=five;
 put(detail,'summary','',five?'五张复式 · 每张1倍':'最少 '+rows.length+' 行 · 复式 '+(rows.length-single)+' 行＋单式 '+single+' 行');
 put(detail,'p','muted',five?'每张独立，橙色格内数字全选。75注明细仅供核对，请勿重复填写。':'每行独立，1倍。橙色格内数字全选，原75注无需再填。');
 if(game==='nine')put(detail,'p','muted','留空场号 '+numbers.filter(n=>!slots.includes(n)).map(padded).join(' '));
 const progress=put(detail,'p','lottery-budget');
 const csv=[[unit+'号',...numbers.map(n=>'第'+padded(n)+'场'),'注数','金额（元）']];
 const button=put(detail,'button','',five?'导出五张复式 CSV':'导出合并表 CSV');
 button.type='button';
 button.onclick=()=>download(csv.map(row=>row.map(csvCell).join(',')).join('\r\n'),issue.number+'-'+label+(five?'-五张复式.csv':'-合并表.csv'));
 const update=()=>{progress.textContent='本页已核对 '+detail.querySelectorAll('input:checked').length+' / '+rows.length+' '+unit;};
 rows.forEach(({row,count},i)=>{
  const cells=numbers.map(n=>row[slots.indexOf(n)]??'');
  csv.push([i+1,...cells,count,2*count]);
  const slip=put(detail,'label','slip');
  const check=put(slip,'input');check.type='checkbox';check.onchange=update;
  put(slip,'strong','','第'+padded(i+1)+unit+' · '+count+'注 · '+2*count+'元');
  const grid=put(slip,'span','slip-grid');
  cells.forEach((cell,j)=>{
   const b=put(grid,'b',!cell?'blank':cell.length>1?'multi':'');
   put(b,'small','',padded(j+1));put(b,'span','',cell||'—');
  });
 });
 update();
}
function showPlan(block,issue,game,label){
 const plan=issue.plans[game];
 if(!plan){put(block,'p','muted',label+' · 有效场次不足');return;}
 const card=put(block,'div','lottery-plan');
 put(card,'p','lottery-budget',label+' · '+plan.lines+'注 · ¥'+plan.cost);
 const slots=plan.numbers.map(n=>String(n).padStart(2,'0'));
 put(card,'p','slots','场号 '+slots.join(' '));
 showMerged(card,issue,game,label);
 const detail=put(card,'details');
 const five=plan.format==='five-v1';
 put(detail,'summary','',five?'核对五张展开的75注':'查看全部75注');
 put(detail,'p','muted','每行一注，按上方场号顺序从左到右读取');
 put(detail,'pre','',plan.tickets.map((line,i)=>String(i+1).padStart(2,'0')+'   '+line).join('\n'));
 const button=put(card,'button','','导出75注 CSV');
 button.type='button';
 button.onclick=()=>{
  const rows=[['注号',...slots.map(n=>'第'+n+'场')],...plan.tickets.map((line,i)=>[i+1,...line])];
  download(rows.map(row=>row.map(csvCell).join(',')).join('\r\n'),issue.number+'-'+label+(five?'-五张展开':'')+'.csv');
 };
}
function drawPanel(host,records){
 const all=Object.values(records).sort((a,b)=>b.number.localeCompare(a.number));
 if(!all.length)return;
 host.hidden=false;
 const section=put(host,'section','lottery-issue');
 put(section,'h3','','足彩开奖跟踪 · 正式推荐');
 for(const [game,label] of [['sfc','14场'],['nine','任选9']]){
  const rows=all.filter(r=>r.games.includes(game)),done=rows.filter(r=>r.results);
  if(!rows.length)continue;
  const hit=done.filter(r=>r.results[game].first>0).length;
  const percent=done.length?'（'+(hit*100/done.length).toFixed(1)+'%）':'';
  const runner=game==='sfc'?' · 最高13场 '+done.filter(r=>r.results.sfc.best===13).length+'期':'';
  put(section,'p','',label+' · 全中 '+hit+'/'+done.length+'期'+percent+runner+' · 待核 '+(rows.length-done.length)+'期');
 }
 const settled=all.flatMap(row=>Object.values(row.results||{})).filter(r=>Number.isInteger(r.net));
 const amount=n=>n.toLocaleString('zh-CN')+'元';
 if(settled.length){
  const sum=k=>settled.reduce((acc,r)=>acc+r[k],0);
  put(section,'p','lottery-budget','五张版模拟累计 · 投入 '+amount(sum('cost'))+' · 奖金 '+amount(sum('winnings'))+' · 税前净盈亏 '+amount(sum('net')));
  put(section,'p','muted','按每套150元统计已核方案。待核期次和历史回测不计入。');
 }
 const details=put(section,'details');put(details,'summary','','逐期开奖、命中场数与模拟奖金');
 for(const row of all){
  const item=put(details,'p','');
  const link=put(item,'a','','第'+row.number+'期');link.href='?day='+row.day+'#lottery14';
  if(!row.results){item.append(' · '+row.drawing+' 开奖 · 待核');continue;}
  item.append(' · '+(row.drawn||row.drawing)+' · '+row.draw);
  for(const [key,r] of Object.entries(row.results)){
   if(r.perSlip)put(details,'p','muted',(key==='sfc'?'14场':'任选9')+'第1至5张命中 '+r.perSlip.join('、')+' 场');
   put(details,'p','',(key==='sfc'?'14场':'任选9')+' · 最高命中 '+r.best+' 场 · 一等奖 '+r.first+' 注'+(key==='sfc'?' · 二等奖 '+r.second+' 注':'')+(Number.isInteger(r.net)?' · 奖金 '+amount(r.winnings)+' · 税前净额 '+amount(r.net):''));
  }
 }
}
function lotteryPanel(data){
 const host=$('lottery14');host.replaceChildren();host.hidden=true;
 if(!data)return;
 const serial=state.request;
 if(data.tracking?.some(line=>line.includes('五张版模拟核奖')||line.includes('暂不计入盈亏'))){
  host.hidden=false;
  const review=put(host,'section','lottery-issue');
  put(review,'h3','','当日午报 · 足彩核奖');
  for(const line of data.tracking)put(review,'p','',line);
 }
 if(data.schema===2)getPublic('lottery-results.json').then(text=>{
  if(serial===state.request)drawPanel(host,JSON.parse(text));
 }).catch(()=>{if(serial===state.request){host.hidden=false;put(host,'p','muted','开奖跟踪暂时无法读取。');}});
 if(data.state==='no_issue')return;
 host.hidden=false;put(host,'h2','',data.schema===2?'传统足彩 · 14场与任选9':'传统足彩14场胜负彩');
 if(data.state==='unavailable')put(host,'p','muted','官方期次尚未核实。');
 for(const issue of data.issues||[]){
  const block=put(host,'section','lottery-issue');put(block,'h3','','第'+issue.number+'期 · '+issue.closing+' 停售');
  const source=safeLink(issue.source);if(source){const link=put(block,'a','','官方期次公告');link.href=source;link.target='_blank';link.rel='noopener noreferrer';}
  if(issue.plans&&Object.keys(issue.plans).length){
   put(block,'p','','均衡版 · 两套方案任选其一，每注2元。3 主胜，1 平局，0 客胜。');
   if(issue.revisionNote)put(block,'p','lottery-budget',issue.revisionNote);
   showPlan(block,issue,'sfc','14场胜负彩');
   showPlan(block,issue,'nine','任选9');
   table(block,['号','对阵','任选9','首选','主胜','平局','客胜','开球（北京）'],issue.matches.map(m=>[String(m.number).padStart(2,'0'),m.home+'－'+m.away,issue.plans.nine.numbers.includes(m.number)?'入选':'—',m.first||'—',...(m.probabilities||['—','—','—']),m.kickoff?.slice(5)||m.day]));
  }else{
  if(issue.state==='complete')put(block,'p','lottery-budget','均衡版 · '+issue.lines+'注 · ¥'+issue.cost+'（3 胜 / 1 平 / 0 负）');
  else put(block,'p','muted',issue.state==='closed'?'已停售，未生成方案。':'赛前模型数据不足，未生成整期方案。');
  table(block,['号','对阵','复式','首选','主胜','平局','客胜','开球（北京）'],(issue.matches||[]).map(m=>[String(m.number).padStart(2,'0'),m.home+'－'+m.away,(m.choices||[]).join('/')||'—',m.first||'—',...(m.probabilities||['—','—','—']),m.kickoff?.slice(5)||m.day]));
  }
  for(const note of issue.notes||[])put(block,'p','muted',note);
 }
 for(const note of data.notes||[])put(host,'p','muted',note);
}
function status(msg,error=false){const el=$('load-state');el.textContent=msg;el.classList.toggle('error',error);el.hidden=!msg;}
function actionStatus(msg){const e=$('action-status');e.textContent=msg;e.hidden=!msg;}
function download(content,name){const blob=new Blob(['\uFEFF',content.replace(/^\uFEFF/,'')],{type:'text/csv;charset=utf-8'});const href=URL.createObjectURL(blob);const a=elem('a');a.href=href;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(href),2000);}
function csvCell(v){const s=String(v??'');return '"'+s.replace(/"/g,'""')+'"';}
function exportFiltered(){const headers=['比赛ID','开赛时间(北京)','赛事','主队','客队','推荐等级','分级建议','均衡版首选',...probFields,'筛选说明'];const rows=state.visible.map(r=>headers.map(k=>csvCell(r.row[k])).join(','));download(headers.map(csvCell).join(',')+'\r\n'+rows.join('\r\n')+'\r\n','筛选-'+state.filename);actionStatus('已导出 '+rows.length+' 场。');}
async function copyFiltered(){
 const lines=state.visible.map(r=>`${r.at} ${r.league} ${r.home} vs ${r.away}｜${r.tier} ${r.action}｜首选 ${r.pick}｜${outcomes.map((k,i)=>k+' '+r.texts[i]).join('｜')}`);const text=lines.join('\n');
 actionStatus('正在复制…');
 const fallback=$('copy-fallback');fallback.hidden=true;try{if(!navigator.clipboard)throw new Error();await navigator.clipboard.writeText(text);actionStatus('已复制 '+lines.length+' 场。');}
 catch{fallback.value=text;fallback.hidden=false;fallback.focus();fallback.select();try{if(document.execCommand('copy')){fallback.hidden=true;actionStatus('已复制 '+lines.length+' 场。');return;}}catch{}actionStatus('已选中结果，可长按或使用浏览器复制。');}
}

function refreshBack(){$('back-filters').hidden=$('dash-tools').hidden||$('result-count').getBoundingClientRect().bottom>=0;}

function initEvents(){
 for(const id of controls)$(id).addEventListener(id==='q'?'input':'change',update);
 $('mode-nav').addEventListener('click',e=>{
  const button=e.target.closest('button[data-mode]');
  if(button){state.mode=button.dataset.mode;update();}
 });
 $('reset').addEventListener('click',reset);
 $('advanced-btn').addEventListener('click',()=>{
  const open=optionalPanel($('advanced-btn'),$('advanced'));
  $('advanced-btn').textContent=open?'收起筛选':'更多筛选';
 });
 $('previous-toggle').addEventListener('click',()=>{
  const open=optionalPanel($('previous-toggle'),$('previous-data'));
  const label=$('previous-short');label.textContent=label.dataset.label+(open?'　−':'　＋');
 });
 $('copy').addEventListener('click',copyFiltered);
 $('export').addEventListener('click',exportFiltered);
 $('original').addEventListener('click',()=>{download(state.csv,state.filename);actionStatus('已下载完整 CSV。');});
 window.addEventListener('scroll',refreshBack,{passive:true});
 $('back-filters').addEventListener('click',()=>$('tier-nav').scrollIntoView({block:'start'}));
 window.addEventListener('focus',()=>{if($('upcoming').checked)update();});
}

// Pages reads the immutable daily files that the existing noon workflow already archives.
async function publicFetch(url,options){const controller=new AbortController();const timer=setTimeout(()=>controller.abort(),8500);try{return await fetch(url,{...options,signal:controller.signal});}finally{clearTimeout(timer);}}
async function getPublic(path,ref='reports'){
 const base=ref==='reports'?csvBase:csvBase.slice(0,-'reports/'.length)+ref+'/';
 const options={cache:'no-store',credentials:'omit'};let first;
 try{first=await publicFetch(base+path+'?view='+Date.now(),options);if(first.ok)return await first.text();}catch{}
 try{const second=await publicFetch(apiBase+path+'?ref='+ref,{...options,headers:{Accept:'application/vnd.github.raw+json'}});if(second.ok)return await second.text();if(second.status===404||first?.status===404)throw new Error('该日期暂无正式午报');throw new Error('读取公开档案失败（'+second.status+'）');}
 catch(err){if(first?.status===404)throw new Error('该日期暂无正式午报');if(err instanceof TypeError||err.name==='AbortError')throw new Error('网络连接失败，请点击查看重试。');throw err;}
}
function validDay(day){return /^\d{4}-\d{2}-\d{2}$/.test(day)&&Number.isFinite(Date.parse(day));}
function nextDay(day){const date=new Date(day+'T00:00:00Z');date.setUTCDate(date.getUTCDate()+1);return date.toISOString().slice(0,10);}
function clearReport(){state.records=[];state.visible=[];state.csv='';$('dash-tools').hidden=true;$('back-filters').hidden=true;$('list').replaceChildren();$('empty').hidden=true;$('raw-report').hidden=true;$('action-status').hidden=true;$('copy-fallback').hidden=true;previousLines([]);notices([]);lotteryPanel(null);}
async function showPublic(requested,ref='reports'){
 const serial=++state.request;clearReport();status('正在读取公开午报…');$('source').textContent='公开归档';$('range').textContent=requested?'北京时间 '+requested+' 午报':'正在读取最新午报';
 try{
  let day=requested;
  if(!day){const index=await getPublic('README.md');const hit=index.match(/^\[打开 (\d{4}-\d{2}-\d{2}) 报告目录\]/m);if(!hit)throw new Error('最新正式午报日期无法核实');day=hit[1];}
  if(!validDay(day))throw new Error('日期格式无效');
  const meta=JSON.parse(await getPublic(day+'/status.json',ref));
  if(meta.date!==day||!['本机 ORCA','云端补跑'].includes(meta.source)||!Number.isInteger(meta.matches)||meta.matches<0)throw new Error('正式午报日期、来源或场数异常');
  let raw='',rows=[];if(meta.matches){raw=await getPublic(day+'/matches.csv',ref);rows=parseCsv(raw);if(rows.length!==meta.matches)throw new Error('报告场数与公开回执不一致');}
  if(serial!==state.request)return;
  const range='北京时间 '+day+' 12:00 至 '+nextDay(day)+' 12:00 前 · 188项白名单赛事 · 固定五家初赔';$('range').textContent=range;$('source').textContent=meta.source;$('report-day').value=day;$('raw-report').href=gitBase+day;$('raw-report').hidden=false;
  previousLines(Array.isArray(meta.previous_noon)?meta.previous_noon:[]);notices(Array.isArray(meta.notes)?meta.notes:[]);lotteryPanel(meta.lottery14);status('已读取 '+meta.matches+' 场正式赛前预测。');
  const newUrl=new URL(location.href);newUrl.searchParams.set('day',day);if(ref==='reports')newUrl.searchParams.delete('revision');history.replaceState(null,'',newUrl);
  if(!rows.length){$('empty').hidden=false;$('empty').textContent='该日没有符合条件的比赛。';return;}
  if(!rows[0][f.tier]){$('empty').hidden=false;$('empty').textContent='该日沿用早期报告格式，请打开原始归档查看。';return;}
  const normalized=normalize(rows);const totals=groupMetrics(normalized);
  if(meta.tiers&&levels.some(k=>normalized.filter(r=>r.tier===k).length!==meta.tiers[k]))throw new Error('公开回执与分级场数不符');
  if(Number.isInteger(meta.tier_double)&&totals.double!==meta.tier_double)throw new Error('公开回执与双选场数不符');
  loadRecords(normalized,raw,day+'-午报.csv');status('');
 }catch(err){if(serial!==state.request)return;$('list').replaceChildren();$('dash-tools').hidden=true;$('empty').hidden=true;status(err.message||'读取失败，请稍后重试。',true);}
}

initEvents();
if(context.mode==='pages'){
 $('date-controls').hidden=false;$('load-date').addEventListener('click',()=>showPublic($('report-day').value));$('load-latest').addEventListener('click',()=>showPublic(''));
 // A corrected report can pin its own files while settlement stays live.
 const params=new URL(location.href).searchParams,day=params.get('day')||'',revision=params.get('revision')||'';
 if(validDay(day))$('report-day').value=day;
 showPublic(day,validDay(day)&&/^[0-9a-f]{40}$/.test(revision)?revision:'reports');
}else{
 const previous=[...document.querySelectorAll('.previous-noon')];const lines=previous.map(n=>n.textContent);previous.forEach(n=>n.remove());previousLines(lines);notices(context.issues||[]);
 try{const raw=JSON.parse($('dashboard-csv').textContent),rows=parseCsv(raw);if(rows.length!==context.count)throw new Error('报告场次与 CSV 不一致');loadRecords(normalize(rows),raw,context.filename);status('');}catch(err){status(err.message||'无法加载报告。',true);}
}
"""


def inline_json(value):
    # Data inside a script tag must not be able to terminate the element.
    return (json.dumps(value, ensure_ascii=False).replace("<", "\\u003c")
            .replace(">", "\\u003e").replace("&", "\\u0026"))


def fallback_cards(rows):
    items = []
    for row in rows:
        tier, action, reason = (row[k] for k in ("推荐等级", "分级建议", "筛选说明"))
        probs = "｜".join(k + " " + row["均衡版" + k + "概率"] for k in ("主胜", "平局", "客胜"))
        first = row["均衡版首选"]
        title = row["开赛时间(北京)"] + " " + row["赛事"] + " " + row["主队"] + " vs " + row["客队"]
        items.append(
            f'<details class="match fallback" data-id="{escape(row["比赛ID"])}" data-tier="{escape(tier)}">'
            f'<summary><strong>{escape(title)}</strong><span>{escape(probs)}</span>'
            f'<b>{escape(tier)} · {escape(action)}</b><span>首选 {escape(first)}</span></summary>'
            f'<div class="match-body">{escape(reason)}。预测时间 {escape(row["预测时间(北京)"])}。'
            f'<p>完整初盘及模型对照见同批次 CSV。</p></div></details>'
        )
    return "\n".join(items)


def page(context, raw_csv="", fallback=""):
    body = (SHELL.replace("__RANGE__", escape(context.get("range", "正在读取正式午报")))
            .replace("__SOURCE__", escape(context.get("source", "公开归档")))
            .replace("__FALLBACK__", fallback))
    return ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>球探胜平负 · 比赛推荐</title><style>' + CSS + '</style></head><body>' + body
            + '<script id="dashboard-context" type="application/json">' + inline_json(context) + '</script>'
            + '<script id="dashboard-csv" type="application/json">' + inline_json(raw_csv) + '</script>'
            + '<script>' + JS + '</script></body></html>')


def local_page(csv_path, header, generated, issues, count):
    raw = csv_path.read_text(encoding="utf-8-sig")
    records = list(csv.DictReader(StringIO(raw)))
    if len(records) != count:
        raise ValueError("交互报告与 CSV 场次不一致")
    context = {"mode": "local", "range": header, "source": "赛前快照", "issues": list(issues),
               "generated": generated.isoformat(sep=" "), "count": count,
               "filename": csv_path.name.replace(".partial.csv", ".csv")}
    return page(context, raw, fallback_cards(records))


def pages_html():
    return page({"mode": "pages"})


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[2] / "docs" / "index.html"
    target.parent.mkdir(exist_ok=True)
    target.write_text(pages_html(), encoding="utf-8")
