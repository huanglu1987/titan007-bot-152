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
            for r in table:
                values=[r[k] for k in archive.BALANCED_PROBS]
                self.assertAlmostEqual(sum(float(v[:-1]) for v in values),100.)
                shown=f'主胜 {values[0]}｜平局 {values[1]}｜客胜 {values[2]}'
                self.assertIn(shown+'</td><td><b>推荐 '+r['均衡版首选'],files['matches.html'])
                self.assertIn('**推荐 '+r['均衡版首选'],files['README.md'])
                self.assertIn('|'.join(values),files['README.md'])
                self.assertIn(shown+' → 推荐 '+r['均衡版首选'],buf.getvalue())
            with self.assertRaises(ValueError):
                archive.validate(day,files['matches.csv'].replace('均衡版平局概率','缺项'),files['matches.html'],6)
            self.assertIn('均衡版正式首选',files['README.md'])
            self.assertIn('均衡版 正式首选',files['matches.html'])
            self.assertEqual(json.loads(files['status.json'])['primary_model'],'均衡版')
            scores=[dict(r,hg=1,ag=1) for r in rows]
            self.assertIn('均衡版 正式首选 '+str(picks.count('平局'))+'/6',' '.join(noon.previous_noon.grade(day,table,scores)))
            with self.assertRaises(ValueError):
                archive.validate(day,files['matches.csv'].replace('均衡版首选','缺项'),files['matches.html'],6)
