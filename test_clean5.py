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
