import csv
import io
import json
import unittest
from pathlib import Path
import review342
import offline342
import t15_scope

class Policy(unittest.TestCase):
    def test_consistency(self):
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parent/'outputs/球探胜平负'))
        import league188
        config=json.loads(Path(__file__).with_name('league188.json').read_bytes())
        self.assertEqual(config['min_books'],5)
        self.assertEqual(len(set(config['league_ids'])),188)
        for module in (league188,t15_scope,review342,offline342):
            self.assertEqual(set(config['league_ids']),module.LEAGUES)
            self.assertFalse(module.allowed({}))
        self.assertEqual(config['transition_20261217'],review342.TRANSITION)

    def test_review(self):
        day='2026-12-18'
        g=dict.fromkeys(review342.FIELDS+review342.MODEL,'')
        g.update(比赛ID='123',赛事编号='36',赛事='英超',主队='主',客队='客',模型版本='29.3',首选='主胜',欧赔家数='5')
        g.update({review342.DATE:day+' 20:00','预测时间(北京)':day+' 11:50','欧赔采集时间':day+'T11:49:00+08:00'})
        for i in range(5):
            for key,val in zip(['胜','平','负','最早明细时间'],['2','3','3',day+' 08:00']):
                g[str(i)+'·'+key]=val
        for override,accepted in [({},True),({'赛事编号':'999999'},False),({'赛事编号':''},False),
              ({'欧赔家数':'4'},False),({'2·胜':'0'},False),({'1·最早明细时间':day+' 11:52'},False)]:
            s=io.StringIO()
            w=csv.DictWriter(s,fieldnames=list(g))
            w.writeheader()
            w.writerow(dict(g,**override))
            for module in (review342,offline342):
                self.assertEqual(bool(module.parse(s.getvalue().encode(),day)),accepted)
