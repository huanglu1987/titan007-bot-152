import unittest
from unittest.mock import patch
import numpy as np
import clean_history as h
import clean5 as c

X = np.array([[2.5,3.4,2.7,2.37,3.2,2.6,2.5,3.35,2.7,2.51,3.41,2.74,2.45,3.2,2.7]])


class Parallel(unittest.TestCase):
    def test_original(self):
        d = next(c.infer(X))
        self.assertEqual(d["pick"],"平局")
        np.testing.assert_allclose(d["probs"],[.3227937,.53782683,.13937947],atol=1e-6)
        self.assertEqual(d["ids"],[260,641,1987,966,792])
        self.assertEqual(d["counts"],"1/3/1")

    def test_missing_dimensions_do_not_favor_new_records(self):
        w,booster=c.weights()
        base=next(c.infer(X))
        fixture=dict(w)
        fixture["history"]=np.array([[*base["gaps"],.9,1.]]*5)
        fixture["pairs"]=np.array([base["pair"]]*5)
        recent=dict(sid=7777777,gaps=[.41,.03],pair=base["pair"],result="主胜")
        with patch.object(c,"weights",return_value=(fixture,booster)):
            self.assertNotIn(recent["sid"],next(c.infer(X,[recent]))["ids"])

    def test_rolling(self):
        r = dict(sid=3456789,at="2026-12-18 15:00",day="2026-12-18",lg="36",
                 home="甲",away="乙",league="模拟",pick="客胜",opening=dict(zip(c.BOOKS,X.reshape(5,3))))
        short = dict(r,sid=3456790,opening={})
        db = {"games":{},"days":{}}
        for _ in range(2):
            h.register(db,r["day"],{str(x["sid"]):x for x in (r,short)})
        self.assertEqual(len(db["games"]),2)
        clock = h.t.bj("2026-12-19 11:00")
        h.settle(db,clock,lambda *_:[dict(r,hg=1,ag=2,home="丙")])
        game = db["games"][str(r["sid"])]
        self.assertNotIn("result",game)
        h.settle(db,clock,lambda *_:[dict(r,hg=1,ag=2),dict(short,hg=1,ag=1)])
        self.assertEqual(game["result"],"客胜")
        self.assertNotIn("pair",db["games"][str(short["sid"])])
        with patch.object(c,"ledger",return_value=([game],"在线")):
            self.assertFalse(c.pool("2026-12-19 10:59:59",set())[0])
            self.assertFalse(c.pool("2026-12-20 11:00:00",{r["sid"]})[0])
            pool,_ = c.pool("2026-12-20 11:00:00",set())
            d = next(c.infer(X,pool))
            self.assertEqual(d["ids"][0],r["sid"])
            self.assertEqual(d["pick"],"平局")


class Top30(unittest.TestCase):
    def test_golden_rank_and_pick(self):
        import top30 as t
        pool=t.base("2026-12-19 12:00")
        self.assertEqual(len(pool[0]),11506)
        features=list(c.features(X))
        self.assertEqual(features[0]['pick'],'平局')
        row=next(t.score(features,pool))
        self.assertEqual(row['pick'],'主胜')
        self.assertEqual(row['ids'],[2910941,3047595,3111966,3077046,2940233])
        self.assertEqual(row['rank'][:5],[2962687,3011329,2921261,3037148,3007235])
        self.assertEqual(row['strong_counts'],'13/9/8')
        self.assertEqual(len(set(row['rank'])),30)
        self.assertEqual(row['pattern'],[[0,0],[0,1],[1,1],[0,2],[0,2],[0,2]])

    def test_no_future_and_daily_records(self):
        import top30 as t
        seed=t.seed()[0]
        self.assertEqual(set(seed),{'at','ids','results','gaps','patterns','pairs','original'})
        self.assertEqual(len(t.base('2026-10-01 12:00')[0]),2300)
        r=dict(sid=9999911,at='2026-12-18 16:00',day='2026-12-18',
               checked='2026-12-19T11:00:00+08:00',result='客胜',gaps=[.3,.1],pair='主胜-客胜')
        new=dict(r,sid=9999912,pattern=[[0,2]]*6)
        with patch.object(c,'ledger',return_value=([r,new],"在线")):
            self.assertEqual(len(t.history("2026-12-19 10:59:00",set())[0][0]),11506)
            pool,_=t.history("2026-12-19 11:01:00",set())
            self.assertEqual(len(pool[0]),11508)
            self.assertEqual(pool[3][-1].tolist(),new["pattern"])
            self.assertEqual(len(t.history("2026-12-19 11:01:00",{r["sid"]})[0][0]),11507)

    def test_dynamic_and_cross(self):
        import top30 as t
        scores = [.45,.35,.20]
        self.assertEqual(t.dynamic(scores,[4,4,4])[0],"平局")
        for v in [[3,3,3],[5,3,4],[0,0,0]]:
            self.assertEqual(t.dynamic(scores,v)[0],"")
        self.assertEqual(t.dynamic([.6,.3,.1],[4,4,4])[0],"")
        r = dict(pick="平局",top30=dict(pick="主胜",backup="平局"))
        self.assertEqual(t.relation(r),"交叉一致")
        self.assertEqual(t.flag(r),"分歧")
        r["pick"]="客胜"
        self.assertEqual(t.relation(r),"完全分歧")
        self.assertEqual(len(t.columns({"top30":{"missing":"缺项"}})),len(t.COLUMNS))

    def test_priority(self):
        import top30 as t
        rows=[dict(at="12:00",sid=i,pick="主胜",top30=d) for i,d in
              enumerate([{"pick":"客胜"},{"missing":"立博"},{"pick":"主胜"}])]
        self.assertEqual([t.flag(r) for r in t.priority(rows)],["一致","分歧","未覆盖"])
        self.assertEqual([r["sid"] for r in rows],[0,1,2])


class Pure30(unittest.TestCase):
    def test_history(self):
        import pure30 as p
        pool,_=p.history("2026-12-17 11:30:00",set())
        x=p.normalize(X)
        r=next(p.match(pool,x))
        self.assertEqual((r['pick'],r['second'],r['counts']),("主胜","","14/9/7"))
        self.assertEqual(r["ids"][:3],[3000556,3040812,3005418])
        extra=dict(sid=8888888,at="2026-12-18 18:00",checked="2026-12-19T10:30:00+08:00",result="客胜",x15=x[0].tolist())
        with patch.object(c,"ledger",return_value=([extra],"在线")):
            self.assertEqual(len(p.history("2026-12-19 10:30:00",set())[0][0]),9206)
            self.assertEqual(len(p.history("2026-12-19 10:31:00",{8888888})[0][0]),9206)
            self.assertEqual(next(p.match(p.history("2026-12-19 10:31:00",set())[0],x))["ids"][0],8888888)

    def test_only_first(self):
        import pure30 as p
        self.assertEqual(p.decide([13,10,7]),("主胜","平局"))
        self.assertEqual(p.decide([14,10,6]),("主胜",""))
        r=dict(pick="平局",top30=dict(pick="平局"),pure30=dict(pick="主胜",second="平局"))
        self.assertEqual(p.group(r),"两方一致")
        r["pure30"]={"pick":"平局"}
        self.assertEqual(p.group(r),"三方一致")
        r["pure30"]={}
        self.assertEqual(p.group(r),"未齐")
