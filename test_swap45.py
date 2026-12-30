import unittest
from unittest.mock import patch
from datetime import datetime
import numpy as np
from test_divergence45 import row,csv_row
import divergence45 as d
import swap45 as sw
import previous_noon
import clean_history


def fixture(sid,level='重点推荐',advice='主胜',**kwargs):
    r=row(sid,level,advice,**kwargs)
    if '＋' in advice:r['tier']=(level,advice,'低赔方不胜概率至少65%')
    if r['top30']['backup']=='':
        r['top30']['scores']=[.20,.50,.30]
    return r


def export(r):
    out=csv_row(r)|dict(zip(sw.COLUMNS,sw.columns(r)))
    out['Top30综合得分']='/'.join(f'{x:.4f}' for x in r['top30']['scores'])
    return out


def predict(rows):
    probs={1:[.3,.55,.15],2:[.8,.12,.08],3:[.4,.35,.25],4:[.2,.7,.1]}
    return np.tile([0,1,2],(len(rows),1)),np.array([probs.get(r['sid'],[.5,.3,.2]) for r in rows]),None,None


class Swap45(unittest.TestCase):
    def test_scope(self):
        self.assertEqual(sw.scope(fixture(1,backup='')),'两支持·得分排除')
        self.assertEqual(sw.scope(fixture(1,backup='主胜')),'两支持·交叉保留')
        self.assertEqual(sw.scope(fixture(1,third='客胜')),'一支持·真实排除')
        self.assertEqual(sw.scope(fixture(1,backup='',third='客胜')),'一支持·得分排除')
        self.assertIsNone(sw.scope(fixture(1)))
        self.assertIsNone(sw.scope(fixture(1,backup='主胜',third='客胜')))
        self.assertIsNone(sw.scope(fixture(1,'风险提示','暂不推荐',backup='')))

    def test_pair_and_ledger(self):
        rows=[fixture(1,backup=''),fixture(2,'风险提示','主胜＋平局',third='客胜'),
              fixture(3,backup='主胜'),fixture(4,backup=''),fixture(5)]
        rows[3]['at']='2027-01-01 20:00'
        strict=rows[-1]['tier']
        sw.apply(rows,predict)
        self.assertEqual(rows[0]['tier'][1],'主胜＋平局')
        self.assertEqual(rows[1]['tier'][1],'主胜')
        self.assertEqual(rows[1]['tier'][0],'风险提示')
        self.assertEqual(rows[3]['tier'][1],'主胜')
        self.assertEqual(rows[-1]['tier'],strict)
        records=[export(r) for r in rows]
        sw.validate_batch(records)
        stats=sw.report_stats(records)
        self.assertEqual((stats['pairs'],stats['before'],stats['after']),(1,1,1))
        with self.assertRaises(ValueError):sw.validate_batch(records[:1])
        with self.assertRaises(ValueError):sw.validate_batch([dict(records[0],调换45预计优势='0.1'),*records[1:]])
        finals=[dict(rows[0],hg=1,ag=1),dict(rows[1],hg=2,ag=1)]
        text=' '.join(previous_noon.grade(d.START,records[:2],finals))
        self.assertIn('净增 +1 场',text)
        db={'games':{},'days':{}}
        for r,c in zip(rows[:2],records):
            r.update(day=str(d.START),opening={k:v[:3] for k,v in r['eu'].items()},swap45=sw.metadata(c))
        clean_history.register(db,str(d.START),{str(r['sid']):r for r in rows[:2]})
        clean_history.settle(db,clean_history.t.bj('2027-01-01 12:00'),lambda *_:finals)
        self.assertEqual(len(db['swap45']),2)
        with patch.object(previous_noon,'history_database',return_value=db):
            text=' '.join(previous_noon.divergence_cumulative(d.START,records,finals))
        self.assertIn('累计调换45 实际调换 2 场，已结算 2 场',text)
        self.assertIn('净增 +1 场',text)

    def test_missing_actual_backup_real_model_and_failure(self):
        r=fixture(1,backup='')
        roles,q,_,_=d.predict_rows([r])
        self.assertEqual(roles.tolist(),[[0,1,2]])
        self.assertAlmostEqual(q.sum(),1.)
        with patch.object(d,'predict_rows',side_effect=ValueError('missing')):
            sw.apply([r])
        self.assertEqual(r['swap45']['调换45状态'],'计算待核')
        self.assertEqual(r['tier'][1],'主胜')
        sw.validate_batch([export(r)])

if __name__=='__main__':unittest.main()
