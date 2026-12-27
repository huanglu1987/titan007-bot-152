"""End-to-end offline check using synthetic fixtures, without publishing."""
from test_combo import (redirect_stdout, csv, datetime, StringIO, json, Path, tempfile,
                        patch, unittest, archive, noon, p, bot293, predict152, fill)
import final57
import re
import dashboard

class Formal57(unittest.TestCase):
    def test_release(self):
        stamp=datetime(2026,12,21,11,40)
        day=stamp.date()
        start,end=noon.window(day)
        fixtures=[dict(sid=i+10,page=str(day),lg='36',league='模拟',at='2026-12-21 20:00',
                       home='甲',away='乙',neutral=0,major=0) for i in range(7)]
        def prices(rows,refresh):
            fill(rows,refresh)
            for r in rows:
                r['eu_fetched']='2026-12-21T11:35:00+08:00'
                for k in ('eu','pre'):
                    r[k]={c:[*v[:3],v[3].replace('12-17','12-21')] for c,v in r[k].items()}
        with tempfile.TemporaryDirectory() as tmp, patch.object(p,'now',return_value=stamp), \
             patch.object(p,'history_at',return_value=([],[])),patch.object(p,'fill_prices',prices), \
             patch.object(p.bot11,'activity',return_value=({},[])),patch.object(p,'CACHE',Path(tmp)), \
             patch.object(p,'RESULTS',Path(tmp)):
            rows,_,tm=predict152.forecast(fixtures,backend=bot293,noon=True)
            self.assertEqual(len(rows),6)
            picks=[r['balanced'] for r in rows]
            self.assertEqual([r['final57'] for r in rows],['平局','平局','客胜','主胜','客胜','主胜'])
            self.assertTrue(all(r['balanced'] in (r['final57'],'平局') for r in rows))
            self.assertEqual(picks,['平局','平局','平局','主胜','平局','主胜'])
            for r in rows:r['forecast_at']=tm.isoformat(sep=' ')
            with redirect_stdout(StringIO()) as buf,patch.object(p,'now',return_value=start):
                noon.publish(rows,start,end,["测试批次提示"],{},[])
            self.assertIn('均衡版 正式首选',buf.getvalue())
            files=archive.prepare(day,Path(tmp)/'每日午报',len(rows),'本机 ORCA')
            table=list(csv.DictReader(StringIO(files['matches.csv'].lstrip('\ufeff'))))
            self.assertEqual(picks,[r['均衡版首选'] for r in table])
            self.assertEqual(sum(json.loads(files['status.json'])['tiers'].values()),6)
            with self.assertRaisesRegex(ValueError,'分级'):
                archive.validate(day,files['matches.csv'].replace('分级建议','缺项'),files['matches.html'],6)
            for r in table:
                values=[r[k] for k in archive.BALANCED_PROBS]
                self.assertAlmostEqual(sum(float(v[:-1]) for v in values),100.)
                shown=f'主胜 {values[0]}｜平局 {values[1]}｜客胜 {values[2]}'
                import tiers
                advice=tiers.advice([r[k] for k in tiers.COLUMNS])
                self.assertIn(f'data-id="{r["比赛ID"]}" data-tier="{r["推荐等级"]}"',files['matches.html'])
                self.assertIn(shown,files['matches.html'])
                self.assertIn(r['推荐等级']+' · '+r['分级建议'],files['matches.html'])
                self.assertIn('**'+r['推荐等级']+'**|'+r['分级建议']+'|'+r['筛选说明'],files['README.md'])
                self.assertIn('**首选 '+r['均衡版首选'],files['README.md'])
                self.assertIn('|'.join(values),files['README.md'])
                self.assertIn(shown+' → '+advice+' ｜首选 '+r['均衡版首选'],buf.getvalue())
            with self.assertRaises(ValueError):
                archive.validate(day,files['matches.csv'].replace('均衡版平局概率','缺项'),files['matches.html'],6)
            self.assertIn('均衡版正式首选',files['README.md'])
            self.assertIn('均衡版 正式首选',files['matches.html'])
            self.assertEqual(json.loads(files['status.json'])['primary_model'],'均衡版')
            self.assertEqual(json.loads(files['status.json'])['notes'],['测试批次提示'])
            expanded = [r.copy() for r in table]
            _, action, reason = tiers.coverage_pair(0, 0, [.50,.24,.26])
            expanded[0].update({"推荐等级":"风险提示","分级建议":action,"筛选说明":reason,
                                "均衡版首选":"主胜","最低平均初赔项":"主胜",
                                "均衡版主胜概率":"50.0%","均衡版平局概率":"24.0%",
                                "均衡版客胜概率":"26.0%","均衡版概率最高项":"主胜"})
            out=StringIO()
            writer=csv.DictWriter(out,fieldnames=expanded[0].keys())
            writer.writeheader()
            writer.writerows(expanded)
            checked=archive.validate(day,out.getvalue(),files['matches.html'],6)
            self.assertEqual(checked[0]["分级建议"],"主胜＋客胜")
            self.assertEqual(checked[0]["筛选说明"],reason)

            raw=json.loads(re.search(r'<script id="dashboard-csv" type="application/json">([^<]+)</script>',files['matches.html'])[1])
            self.assertEqual(list(csv.DictReader(StringIO(raw))),table)
            self.assertIn('https://huanglu1987.github.io/titan007-bot-152/?day=2026-12-21',files['README.md'])
            scores=[dict(r,hg=1,ag=1) for r in rows]
            self.assertIn('均衡版 正式首选 '+str(picks.count('平局'))+'/6',' '.join(noon.previous_noon.grade(day,table,scores)))
            table[0].update(推荐等级="风险提示",分级建议="主胜＋平局",均衡版首选="主胜")
            stats=noon.previous_noon.grade(day,table,scores[:1])
            self.assertIn("均衡版 正式首选 0/1"," ".join(stats))
            self.assertTrue(any(s.startswith("双选覆盖") and "1/1" in s for s in stats))
            table[0].update(推荐等级="重点推荐",分级建议="主胜＋平局",均衡版首选="主胜")
            table[1].update(推荐等级="普通推荐",分级建议="客胜＋平局",均衡版首选="客胜")
            stats=noon.previous_noon.grade(day,table,scores[:2])
            for level in ("重点推荐","普通推荐"):
                line=next(s for s in stats if s.startswith(level))
                self.assertIn("首选命中 0/1",line)
                self.assertIn("单双混合命中 1/1",line)
                self.assertIn("覆盖命中 1/1",line)
            self.assertTrue(any(s.startswith("双选覆盖") and "2/2" in s for s in stats))
            self.assertTrue(any(s.startswith("合并单选") and "暂无可结算场次" in s for s in stats))
            with self.assertRaises(ValueError):
                archive.validate(day,files['matches.csv'].replace('均衡版首选' ,'缺项'),files['matches.html'],6)

class TierPolicy(unittest.TestCase):
    def test_levels_and_unknown(self):
        import tiers
        def row(i,p,f,pick):
            return dict(sid=i,at='2026-12-22 15:00',tierInput=[f,*p],balanced=tiers.LABELS[pick])
        rows=[row(i,[.83,.1,.07],0,0) for i in range(4)]
        rows.extend([row(4,[.38,.35,.27],0,1),row(5,[.40,.32,.28],0,1),
                     row(6,[.35,.36,.29],0,1),row(7,[.45,.3,.25],-1,0),
                     row(8,[.34,.31,.35],2,0),row(9,[.33,.34,.33],1,1)])
        tiers.assign(rows)
        self.assertEqual([r["tier"][0] for r in rows[:6]],["重点推荐"]*2+["普通推荐"]*2+["重点推荐","普通推荐"])
        self.assertEqual(rows[4]["tier"][:2],("重点推荐","平局＋主胜"))
        self.assertEqual(rows[5]["tier"][:2],("普通推荐","平局＋主胜"))
        summary=tiers.summary(r["tier"] for r in rows)
        self.assertIn("重点推荐 3 场（单选 2 场、双选 1 场）",summary)
        self.assertIn("普通推荐 3 场（单选 2 场、双选 1 场）",summary)
        self.assertIn("风险提示 4 场（双选 2 场、暂不推荐 2 场）",summary)
        self.assertEqual([r["tier"][1] for r in rows[6:]],["平局＋客胜","暂不推荐","主胜＋平局","暂不推荐"])
        tiers.assign(rows[:1])
        self.assertEqual(rows[0]["tier"],("普通推荐","主胜",tiers.ORDINARY_HOLD_REASON))

    def test_dynamic_double(self):
        import tiers
        def row(i,f,pick,*q):
            return dict(sid=i,at='2026-12-22 15:00',tierInput=[f,*q],balanced=tiers.LABELS[pick])
        rows=[row(i,0,0,.83,.1,.07) for i in range(4)]
        rows.extend([row(4,0,1,.37,.35,.28),row(5,0,1,.37,.30,.33)])
        tiers.assign(rows)
        self.assertEqual(rows[4]['tier'][:2],('重点推荐','平局'))
        self.assertEqual(rows[5]['tier'],('风险提示','平局＋客胜','低赔方不胜概率至少63%（原普通推荐）'))
        rest=[row(6,2,0,.33,.30,.37),row(7,2,0,.33,.29999,.37001),
              row(8,0,0,.36,.34,.30),row(9,0,2,.35,.32,.33)]
        tiers.assign(rest)
        self.assertEqual(rest[0]['tier'],('风险提示','主胜＋平局','低赔方不胜概率至少63%（原暂不推荐）'))
        self.assertEqual([r['tier'][1] for r in rest[1:]],['暂不推荐','暂不推荐','平局＋客胜'])
        self.assertEqual(rest[3]['tier'][2],'低赔方不胜概率至少65%')

    def test_recommendation_pair_boundaries(self):
        import tiers
        focus,ordinary,risk=tiers.LEVELS
        first,reason=tiers.supplemental_pair(focus,2,0,[.362,.26,.378])
        self.assertEqual(first,"主胜＋客胜")
        self.assertIn("低赔次选至少37.8%",reason)
        self.assertIsNone(tiers.supplemental_pair(focus,2,0,[.363,.26,.377]))
        self.assertEqual(tiers.supplemental_pair(focus,0,0,[.65,.217,.133])[0],"主胜＋平局")
        self.assertIsNone(tiers.supplemental_pair(focus,0,0,[.65,.216,.134]))
        self.assertEqual(tiers.supplemental_pair(ordinary,2,0,[.30,.306,.394])[0],"主胜＋客胜")
        self.assertIsNone(tiers.supplemental_pair(ordinary,2,0,[.301,.306,.393]))
        self.assertEqual(tiers.supplemental_pair(ordinary,0,0,[.65,.229,.121])[0],"主胜＋平局")
        self.assertIsNone(tiers.supplemental_pair(risk,0,0,[.65,.25,.1]))
        self.assertTrue(tiers.valid_display_pair(focus,first,reason,"主胜","客胜",[362,260,378]))
        self.assertFalse(tiers.valid_display_pair(focus,"客胜＋主胜",reason,"主胜","客胜",[362,260,378]))
        self.assertFalse(tiers.valid_display_pair(focus,first,reason,"主胜","客胜",[380,270,350]))
        self.assertFalse(tiers.valid_display_pair(focus,first,"顺向单选","主胜","客胜",[362,260,378]))

    def test_pair_only_promotion_and_risk_coverage(self):
        import tiers
        focus, ordinary, risk = tiers.LEVELS
        examples = (
            ([.56,.25,.19], 0, ordinary, "主胜＋平局"),
            ([.45,.34,.21], 0, ordinary, "主胜＋平局"),
            ([.50,.24,.26], 0, risk, "主胜＋客胜"),
            ([.44,.28,.28], 0, risk, "暂不推荐"),
            ([.56,.25,.19], -1, risk, "暂不推荐"),
        )
        for i, (q, fav, level, action) in enumerate(examples):
            row = dict(sid=i, at='2026-12-28 15:00', tierInput=[fav,*q], balanced="主胜")
            tiers.assign([row])
            self.assertEqual(row["tier"][:2], (level, action))
            if "＋" in action:
                reason = row["tier"][2]
                units = [round(v*1000) for v in q]
                self.assertTrue(tiers.valid_coverage_pair(level, action, reason, "主胜", "主胜", units))
                self.assertFalse(tiers.valid_coverage_pair(level, action, "顺向单选", "主胜", "主胜", units))
                self.assertFalse(tiers.valid_coverage_pair(level, action, reason, "主胜", "主胜", [440,280,280]))
                self.assertFalse(tiers.valid_coverage_pair(level, "＋".join(action.split("＋")[::-1]), reason,
                                                          "主胜", "主胜", units))

    def test_focus_promotion_priority_and_daily_limit(self):
        import tiers
        # A standalone pair has no original focus allocation and is transferred to ordinary.
        row=dict(sid=99,at='2026-12-29 13:00',tierInput=[0,.58,.26,.16],balanced="主胜")
        tiers.assign([row])
        self.assertEqual(row["tier"][:2],("普通推荐","主胜＋平局"))
        self.assertTrue(row["tier"][2].startswith(tiers.FOCUS_TRANSFER_REASON))
        self.assertTrue(tiers.valid_coverage_pair(*row["tier"],"主胜","主胜",[580,260,160]))
        self.assertFalse(tiers.valid_coverage_pair("重点推荐",row["tier"][1],row["tier"][2],
                                                   "主胜","主胜",[580,260,160]))

    def test_dynamic_ordinary_single_review(self):
        import tiers
        focus,ordinary,risk=tiers.LEVELS
        rows=[]
        def item(sid,level,action,reason,q):
            row=dict(sid=sid,at="2026-12-28 15:00",balanced="主胜",tier=(level,action,reason))
            rows.append((row,0,0,q))
            return row
        focus_rows=[item(i,focus,"主胜","顺向单选",[.60+i*.01,.19,.21-i*.01]) for i in range(6)]
        for i in range(6,8):
            item(i,focus,"主胜＋平局","原双选",[.60,.24,.16])
        for i in range(8,13):
            item(i,ordinary,"主胜＋平局","原双选",[.54,.26,.20])
        held=item(13,risk,"暂不推荐","未入选本批单选",[.65,.18,.17])
        covered=item(14,risk,"主胜＋平局","风险双选覆盖（非低赔次选至少20.0%，两项合计至少75%）",[.64,.205,.155])
        legacy=item(15,risk,"主胜＋平局","低赔方不胜概率至少65%",[.64,.205,.155])
        tiers.adjust_ordinary(rows)
        self.assertEqual(focus_rows[0]["tier"],(ordinary,"主胜",tiers.ORDINARY_TRANSFER_REASON+"顺向单选"))
        self.assertEqual(held["tier"],(ordinary,"主胜",tiers.ORDINARY_HOLD_REASON))
        self.assertEqual(covered["tier"],(ordinary,"主胜",tiers.ORDINARY_REVIEW_REASON))
        self.assertEqual(legacy["tier"][0],risk)
        for row,fav,pick,q in rows:
            level,action,reason=row["tier"]
            if reason.startswith(tiers.ORDINARY_TRANSFER_REASON) or reason in (tiers.ORDINARY_HOLD_REASON,tiers.ORDINARY_REVIEW_REASON):
                values=[round(v*1000) for v in q]
                self.assertTrue(tiers.valid_ordinary_single(level,action,reason,"主胜","主胜",values))
                self.assertFalse(tiers.valid_ordinary_single(level,action,reason,"主胜","主胜",[440,280,280]))

    def test_pages_share_the_dashboard(self):
        generated=Path(__file__).parent/'docs'/'index.html'
        self.assertEqual(generated.read_text(),dashboard.pages_html())
        self.assertIn('导出筛选 CSV',generated.read_text())
