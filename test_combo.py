"""Offline cutover contract. No network, credentials, report publication or bot messages."""
from contextlib import redirect_stdout
import csv
from datetime import datetime, timedelta
from io import StringIO
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import unittest
import gzip
import base64
import archive
from cloud import noon,p,bot293
import predict152

NOW = datetime(2026,12,17,11,40)
PRICES = [(1.70,3.6,4.9),(2.30,3.0,3.1),(2.52,2.85,2.85),
          (2.65,3.10,2.48),(1.33,5.2,8.5),(2.7,3.1,2.7),(2.05,3.1,3.75)]

def fill(rows,refresh):
    for i,r in enumerate(rows):
        price = [*PRICES[i],"2026-12-17 08:00"]
        eu = dict.fromkeys(list(dict.fromkeys([*bot293.clean5.BOOKS,*p.EU]))[:4+i],price)
        r.update(eu=eu,ou={},ah={},notes=[],eu_fetched="2026-12-17T11:35:00+08:00",
                 pre=dict.fromkeys(eu,[*PRICES[i],"2026-12-17 11:20"]))

class Combo(unittest.TestCase):
    def test_fixed_books(self):
        self.assertEqual(bot293.FIXED_BOOKS, {"281","82","104","177","115"})
        q=[2.0,3.3,3.6,"2026-12-17 09:00"]
        row=dict(at="2026-12-17 20:00",eu=dict.fromkeys(p.EU,q),
                 eu_fetched="2026-12-17T12:30:00+08:00")
        self.assertTrue(predict152.eligible(row,bot293))
        for cid in bot293.FIXED_BOOKS:
            partial={k:v for k,v in row["eu"].items() if k!=cid}
            self.assertFalse(predict152.eligible(dict(row,eu=partial),bot293))
            for bad in ([1,3,4,q[3]],q[:3]+["2026-12-17 12:00"],q[:3]):
                self.assertFalse(predict152.eligible(dict(row,eu={**partial,cid:bad}),bot293))

    def test_previous_noon(self):
        from previous_noon import grade
        def row(i, second, third):
            return {"比赛ID":str(i),"预测时间(北京)":"2026-12-17 11:50:00","模型版本":"29.3",
                    "开赛时间(北京)":"2026-12-17 21:00","赛事编号":"36","赛事":"模拟","欧赔家数":"5",
                    "主队":"甲","客队":"乙","首选":"主胜","次选":"平局","双重匹配Top30首选":second,
                    "Top30次选":"","纯初赔首选":third,"纯初赔次选":""}
        rows=[row(1,"主胜","主胜"),row(2,"平局","客胜"),row(3,"",""),row(4,"主胜","主胜")]
        finals=[dict(sid=i,at="2026-12-17 21:00",lg="36",league="模拟",home="甲",away="乙",hg=h,ag=1)
                for i,h in enumerate([2,1,0,1],1)]
        finals[-1]["at"]="2026-12-17 21:10"
        scores=" ".join(grade(NOW.date(),rows,finals))
        for text in ("已结算 3 场，待核 1 场","29.3 首选 1/3","含次选 2/3","Top30 首选 2/2",
                     "纯初赔 首选 1/2","三方首选一致 2 场，首选命中 1/1"):
            self.assertIn(text,scores)
        self.assertNotIn("%"," ".join(grade(NOW.date(),rows,[])))
        conflict=finals+[dict(finals[0],hg=0)]
        self.assertIn("待核 2 场"," ".join(grade(NOW.date(),rows,conflict)))
        with self.assertRaises(ValueError):
            grade(NOW.date(),rows+rows[:1],finals)

    def test_previous_noon_cache_and_shared_history(self):
        import previous_noon as prior
        day = NOW.date()
        today = day + timedelta(days=1)
        row = {"比赛ID":"1","预测时间(北京)":"2026-12-17 11:50:00","模型版本":"29.3",
               "开赛时间(北京)":"2026-12-17 21:00","赛事编号":"36","赛事":"模拟","欧赔家数":"5",
               "主队":"甲","客队":"乙","首选":"主胜","次选":"平局"}
        final = dict(sid=1,at=row["开赛时间(北京)"],lg="36",league="模拟",
                     home="甲",away="乙",page=str(day),hg=2,ag=1)
        stored = dict(final,day=str(day),score=[2,1],result="主胜",checked="2026-12-18T11:30:00+08:00")
        with tempfile.TemporaryDirectory() as tmp, patch.object(prior,"official",return_value=[row]), \
                patch.object(prior.titan,"calendar",side_effect=ValueError("RemoteProtocolError")) as live:
            root = Path(tmp)
            path = root/"finished"/f"{day}.json"
            path.parent.mkdir()
            path.write_text(json.dumps([final]))
            with patch.object(prior,"history_finals",side_effect=AssertionError("缓存完整")):
                self.assertIn("已结算 1 场，待核 0 场",prior.summary(today,root,root)[1])
            live.assert_not_called()
            path.unlink()
            with patch.object(prior,"history_finals",return_value=[final]):
                self.assertIn("已结算 1 场，待核 0 场",prior.summary(today,root,root)[1])
            live.assert_not_called()
            with patch.object(prior,"history_finals",return_value=[]):
                result = prior.summary(today,root,root)
                self.assertIn("待核 1 场",result[1])
                self.assertIn("联网失败",result[-1])
            payload = gzip.compress(json.dumps({"games":{"1":stored,"2":dict(stored,sid=2,result="平局")}}).encode())
            with patch.object(prior.httpx,"get") as http:
                http.return_value.raise_for_status.return_value.json.return_value = {"encoding":"base64","content":base64.b64encode(payload).decode()}
                self.assertEqual([f["sid"] for f in prior.history_finals(day)],[1])

    def test_independent(self):
        self.assertEqual(bot293.risks(0,2,1),("是","是"))
        self.assertEqual(bot293.risks(2,0,0),("是","否"))
        self.assertEqual(bot293.risks(0,1,1),("否","是"))
        for ambiguous in (-1,1):
            self.assertEqual(bot293.risks(ambiguous,0,1),("不适用","是"))

    def test_prediction_and_exports(self):
        fixtures=[dict(sid=i+10,page="2026-12-17",lg="36",league="模拟",at="2026-12-17 20:00",home="甲",away="乙",neutral=0,major=0)
                  for i in range(len(PRICES))]
        day=NOW.date()
        start,end=noon.window(day)
        self.assertIs(noon.outcome_model(start),bot293)
        self.assertEqual(noon.outcome_model(datetime(2026,12,16,12)).VERSION,'15.2')
        with tempfile.TemporaryDirectory() as tmp, patch.object(p,"now",return_value=NOW), \
             patch.object(p,"history_at",return_value=([],[])),patch.object(p,"fill_prices",fill), \
             patch.object(p.bot11,"activity",return_value=({},[])),patch.object(p,"CACHE",Path(tmp)), \
             patch.object(p,"RESULTS",Path(tmp)):
            self.assertEqual(predict152.forecast([dict(fixtures[0],lg="99999")],backend=bot293)[0],[])
            rows,_,tm=predict152.forecast(fixtures,backend=bot293)
            self.assertEqual([len(r['eu']) for r in rows],[5,6,7,8,9,10])
            self.assertTrue(all(r['model_version']=='29.3' and r['outcome_version']=='29.3' for r in rows))
            self.assertEqual(rows[-2]['cold33'],'不适用')
            for r in rows:
                r['forecast_at']=tm.isoformat(sep=' ')
            original=[(r['pick'],r['second'],r['cold33'],r['draw313']) for r in rows]
            self.assertEqual([(v[0],v[2],v[3]) for v in original],[
                ('平局','否','是'),('平局','否','是'),('客胜','是','否'),
                ('主胜','否','否'),('平局','不适用','否'),('主胜','否','是')])
            d=bot293.inputs(rows,[r['_x14'] for r in rows])
            self.assertEqual(d['age'][0,0],40)
            r=rows[0]
            r['pre'][next(iter(r['eu']))]=[1.7,3.6,4.9,"2026-12-17 11:37"]
            self.assertEqual(bot293.inputs(rows,[r['_x14'] for r in rows])['age'][0,0],0)
            with redirect_stdout(StringIO()),patch.object(p,"now",return_value=start):
                noon.publish(rows,start,end,[],{},[])
            self.assertEqual(original,[(r['pick'],r['second'],r['cold33'],r['draw313']) for r in rows])
            files=archive.prepare(day,Path(tmp)/'每日午报',len(rows),'云端试跑')
            status=json.loads(files['status.json'])
            self.assertEqual((status['model'],status['upset_model'],status['draw_model']),('29.3','33','31.3'))
            for phrase in ['33 冷门风险','31.3 平局风险']:
                self.assertIn(phrase,files['README.md'])
                self.assertIn(phrase,files['matches.html'])
            csvrows=list(csv.DictReader(StringIO(files['matches.csv'].lstrip('\ufeff'))))
            self.assertIn("双重匹配Top30首选",files["README.md"])
            self.assertIn("两模型分歧",files["matches.html"])
            self.assertTrue(all(r["双模型对照"] != "未覆盖" and r["纯初赔首选"] for r in csvrows))
            self.assertTrue(all(r["双重匹配Top30首选"] and len(r["历史Top5编号"].split("/"))==5 for r in csvrows))
            self.assertEqual(status["groups"]["未齐"],0)
            self.assertEqual(sum(status["groups"].values()),len(rows))
            self.assertIn("★ 三方一致",files["matches.html"])
            self.assertIn("纯初赔首选",files["README.md"])
            for row in csvrows:
                self.assertEqual(len(set(row["纯初赔30编号"].split("/"))),30)
                self.assertEqual(sum(map(int,row["纯初赔30胜平负"].split("/"))),30)
                with self.assertRaises(ValueError):
                    archive.validate_third(dict(row,三模型对照="未齐"))
            self.assertEqual({r["赛事编号"] for r in csvrows},{"36"})
            self.assertEqual(original,[(r['首选'],r['次选'],r['冷门风险'],r['平局风险']) for r in csvrows])
            bad=files['matches.csv'].replace('冷门风险模型','失效')
            with self.assertRaises(ValueError):archive.validate(day,bad,files['matches.html'],len(rows))
            print('29.3 / 33 / 31.3',original)

if __name__=='__main__':
    unittest.main()
