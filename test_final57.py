"""End-to-end offline check using synthetic fixtures, without publishing."""
from test_combo import (redirect_stdout, csv, datetime, StringIO, json, Path, tempfile,
                        patch, unittest, archive, noon, p, bot293, predict152, fill)
import final57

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
                noon.publish(rows,start,end,[],{},[])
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
                self.assertIn(shown+'</td><td><b>'+advice+'</b></td><td>'+r['均衡版首选'],files['matches.html'])
                self.assertIn('**'+r['推荐等级']+'**|'+r['分级建议']+'|'+r['筛选说明'],files['README.md'])
                self.assertIn('**首选 '+r['均衡版首选'],files['README.md'])
                self.assertIn('|'.join(values),files['README.md'])
                self.assertIn(shown+' → '+advice+' ｜首选 '+r['均衡版首选'],buf.getvalue())
            with self.assertRaises(ValueError):
                archive.validate(day,files['matches.csv'].replace('均衡版平局概率','缺项'),files['matches.html'],6)
            self.assertIn('均衡版正式首选',files['README.md'])
            self.assertIn('均衡版 正式首选',files['matches.html'])
            self.assertEqual(json.loads(files['status.json'])['primary_model'],'均衡版')
            scores=[dict(r,hg=1,ag=1) for r in rows]
            self.assertIn('均衡版 正式首选 '+str(picks.count('平局'))+'/6',' '.join(noon.previous_noon.grade(day,table,scores)))
            table[0].update(推荐等级="风险提示",分级建议="主胜＋平局",均衡版首选="主胜")
            stats=noon.previous_noon.grade(day,table,scores[:1])
            self.assertIn("均衡版 正式首选 0/1"," ".join(stats))
            self.assertTrue(any(s.startswith("双选覆盖") and "1/1" in s for s in stats))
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
        self.assertEqual([r["tier"][1] for r in rows[6:]],["平局＋客胜","暂不推荐","主胜＋平局","暂不推荐"])
        tiers.assign(rows[:1])
        self.assertEqual(rows[0]["tier"][1],"暂不推荐")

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
