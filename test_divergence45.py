"""Scoped policy, numeric artifact, quota carry, and settlement contracts."""
import unittest
from unittest.mock import patch
from datetime import datetime,date
from pathlib import Path
import tempfile
import numpy as np
from test_combo import p,archive,noon,bot293,predict152,fill,redirect_stdout,StringIO,csv
import divergence45 as d
import previous_noon
import clean_history
import tiers

def row(sid,level='重点推荐',advice='主胜',top='平局',backup='客胜',third='主胜'):
    return dict(sid=sid,at='2026-12-31 20:00',lg='36',home='甲',away='乙',league='模拟',neutral=0,
                balanced='主胜',pick='主胜',tierInput=[0,.5,.28,.22],fusionBal=['50.0%','28.0%','22.0%'],
                top30=dict(pick=top,backup=backup,scores=[.20,.50,.30],strong_counts='4/8/10'),
                pure30=dict(pick=third,counts='15/8/7'),tier=(level,advice,'顺向单选'),
                eu={k:[2.,3.4,4.,'2026-12-31 09:00'] for k in ('281','82','104','177','115')},
                pre={},forecast_at='2026-12-31 11:40:00',eu_fetched='2026-12-31T11:35:00+08:00')

def predictor(rows):
    p=np.array([[.20,.35,.45] if r['sid']==1 else [.65,.20,.15] for r in rows])
    return np.tile([0,1,2],(len(rows),1)),p,np.tile([.4,.3,.3],(len(rows),1)),np.repeat(3,len(rows))

def csv_row(r):
    return dict(zip(d.COLUMNS,d.columns(r))) | {
        '比赛ID':str(r['sid']),'开赛时间(北京)':r['at'],'赛事编号':r['lg'],'赛事':r['league'],
        '主队':r['home'],'客队':r['away'],'预测时间(北京)':r['forecast_at'],'模型版本':'29.3','欧赔家数':'5',
        '均衡版首选':r['balanced'],'首选':r['pick'],'双重匹配Top30首选':r['top30']['pick'],
        'Top30次选':r['top30']['backup'],'纯初赔首选':r['pure30']['pick'],
        '推荐等级':r['tier'][0],'分级建议':r['tier'][1],'筛选说明':r['tier'][2],
        '均衡版主胜概率':'50.0%','均衡版平局概率':'28.0%','均衡版客胜概率':'22.0%'}

class Protection45(unittest.TestCase):
    def test_scope_and_exact_quota(self):
        rows=[row(i) for i in (1,2,3)]+[row(4,'风险提示','主胜＋平局'),
              row(5,'风险提示','暂不推荐'),row(6,backup=''),row(7,third='客胜')]
        original=[r['tier'] for r in rows]
        d.apply(rows,datetime(2026,12,31,12),official_day=d.START,predictor=predictor,
                state_loader=lambda *_:d.ZERO)
        self.assertEqual(rows[0]['tier'][1],'平局＋客胜')
        self.assertEqual(rows[0]['balanced'],'主胜')
        self.assertEqual(rows[1]['tier'][1],'主胜')
        self.assertEqual(rows[3]['tier'][1],'主胜＋平局')
        self.assertEqual([r['tier'] for r in rows[4:]],original[4:])
        data=[csv_row(r) for r in rows]
        self.assertEqual(data[0]['分歧45期后配额'],'3/1/1/1')
        self.assertTrue(d.verify_action(data[0]))
        self.assertTrue(d.verify_action(data[3]))
        self.assertFalse(d.verify_action(dict(data[0],分歧45反向支持数='1')))
        with self.assertRaises(ValueError):d.verify_action(dict(data[0],纯初赔首选='客胜'))
        self.assertIsNone(d.metadata(data[4]))
        d.validate_batch(data)
        with self.assertRaises(ValueError):
            d.validate_batch([dict(x,分歧45期后配额='3/0/1/1') for x in data])

    def test_risk_single_and_carry(self):
        self.assertEqual(d.allocate([(d.GROUPS[1],d.START,1,.5,False)],(0,0,1,1)),(set(),(0,0,2,1)))
        r=row(8,'风险提示','主胜＋平局')
        d.apply([r],datetime(2027,1,1,12),official_day=date(2027,1,1),predictor=predictor,
                state_loader=lambda *_:(3,1,1,1))
        self.assertEqual(r['tier'][1],'主胜')
        self.assertIn('单选 1 场、双选 0 场、暂不推荐 0 场',tiers.summary([r['tier']]))
        old=csv_row(r)
        with patch.object(previous_noon,'official',return_value=[old]):
            self.assertEqual(d.load_state(date(2027,1,2),None,None),(3,1,2,1))

    def test_missing_quota_keeps_original(self):
        r=row(1,'重点推荐','主胜＋平局')
        with patch.object(d,'predict_rows',side_effect=AssertionError("不允许预测")):
            d.apply([r],datetime(2027,1,1,12),official_day=date(2027,1,1),
                    state_loader=lambda *_:(_ for _ in ()).throw(RuntimeError("offline")))
        self.assertEqual(r['tier'][1],'主胜＋平局')
        self.assertEqual(r['divergence45']['分歧45状态'],'配额待核')

    def test_portable_weights(self):
        roles,q,m,s=d.predict_rows([row(1)])
        self.assertEqual(roles.tolist(),[[0,1,2]])
        self.assertAlmostEqual(q.sum(),1.)
        self.assertAlmostEqual(m.sum(),1.)
        self.assertTrue(np.isfinite(q).all())
        self.assertTrue(0<=s[0]<=3)
        self.assertEqual(int(d.weights()['train_matches']),8462)

    def test_export_and_archive_after_cutover(self):
        stamp=datetime(2026,12,31,11,40);day=stamp.date();start,end=noon.window(day)
        fixtures=[dict(sid=i+10,page=str(day),lg='36',league='模拟',at='2026-12-31 20:00',home='甲',away='乙',neutral=0,major=0) for i in range(7)]
        def prices(rows,refresh):
            fill(rows,refresh)
            for r in rows:
                r['eu_fetched']='2026-12-31T11:35:00+08:00'
                for k in ('eu','pre'):
                    r[k]={c:[1.90,3.5,4.3,v[3].replace('12-17','12-31')] for c,v in r[k].items()}
        def choose_reverse(rows):
            probs=np.array([[.18,.32,.50] if j==0 else [.65,.20,.15] for j,_ in enumerate(rows)])
            return np.tile([0,1,2],(len(rows),1)),probs,np.tile([.4,.3,.3],(len(rows),1)),np.repeat(3,len(rows))
        with tempfile.TemporaryDirectory() as tmp, patch.object(p,'now',return_value=stamp), \
             patch.object(p,'history_at',return_value=([],[])),patch.object(p,'fill_prices',prices), \
             patch.object(p.bot11,'activity',return_value=({},[])),patch.object(p,'CACHE',Path(tmp)), \
             patch.object(p,'RESULTS',Path(tmp)),patch.object(bot293.clean5,'ledger',return_value=([],"测试")):
            rows,_,tm=predict152.forecast(fixtures,backend=bot293,noon=True)
            self.assertEqual(len(rows),6)
            for j,r in enumerate(rows):
                r.update(forecast_at=tm.isoformat(sep=' '),first293=0,balanced='主胜',peakBal='主胜',
                         tierInput=[0,.65,.20,.15],fusionBal=['65.0%','20.0%','15.0%'])
                r['top30'].update(pick='客胜',backup='平局',scores=[.15,.35,.50])
                r['pure30'].update(pick='主胜' if j<5 else '客胜',second='',counts='18/6/6' if j<5 else '6/6/18')
            with redirect_stdout(StringIO()),patch.object(p,'now',return_value=start),patch.object(d,'predict_rows',side_effect=choose_reverse):
                noon.publish(rows,start,end,[],{},[])
            files=archive.prepare(day,Path(tmp)/'每日午报',len(rows),'本机 ORCA')
            table=list(csv.DictReader(StringIO(files['matches.csv'].lstrip('\ufeff'))))
            self.assertEqual(sum(bool(d.metadata(r)) for r in table),5)
            self.assertEqual(sum(r.get('筛选说明')==d.REASONS['reverse'] for r in table),1)
            self.assertEqual(table[-1]['分歧45版本'],'')
            self.assertTrue(all(r['均衡版首选']=='主胜' for r in table))
            self.assertIn('Top30反向双选',files['matches.html'])
            self.assertIn('Top30反向双选',files['README.md'])
            self.assertEqual(len(archive.validate(day,files['matches.csv'],files['matches.html'],6)),6)

    def test_daily_and_continuing_tracking(self):
        rows=[row(i) for i in (1,2,3)]
        d.apply(rows,datetime(2026,12,31,12),official_day=d.START,predictor=predictor,state_loader=lambda *_:d.ZERO)
        records=[csv_row(r) for r in rows]
        finals=[dict(r,hg=1,ag=1) for r in rows]
        text=' '.join(previous_noon.grade(d.START,records,finals))
        self.assertIn('分级45 完全分歧实际推荐 3 场，双选 1 场',text)
        self.assertIn('Top30反向命中 1/1',text)
        self.assertIn('错误排除原方向 0 场',text)
        db={'games':{},'days':{}}
        for r,c in zip(rows,records):
            r.update(day=str(d.START),opening={k:v[:3] for k,v in r['eu'].items()},divergence45=d.metadata(c))
        clean_history.register(db,str(d.START),{str(r['sid']):r for r in rows})
        clean_history.settle(db,clean_history.t.bj('2027-01-01 12:00'),lambda *_:finals)
        self.assertEqual(len(db['divergence45']),3)
        with patch.object(previous_noon,'history_database',return_value=db):
            line=previous_noon.divergence_cumulative(d.START,records,finals)[0]
        self.assertIn('累计已登记 3 场',line)
        self.assertIn('已结算 3 场',line)
        self.assertIn('反向覆盖 1/1',line)

if __name__=='__main__':unittest.main()
