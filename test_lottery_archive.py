from datetime import date,datetime
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import os
import unittest

import archive
import cloud


DAY=date(2026,12,29)


def manifest():
    matches=[]
    for number in range(1,15):
        choices=['3','1','0'] if number in (7,10) else ['3','1'] if number in (1,8,14) else ['3']
        matches.append(dict(number=number,league='英超',home=f'主队{number}',away=f'客队{number}',day='2026-12-30',sid=number,
                            kickoff='2026-12-30 03:30',forecast_at='2026-12-29 11:40',probabilities=['50.0%','25.0%','25.0%'],first='主胜',choices=choices))
    issue=dict(number='26190',opening='2026-12-27 20:00',closing='2026-12-29 22:00',drawing='2026-12-31',
               source='https://www.sporttery.cn/ctzc/zcgg/20261222/10057465.html',state='complete',matches=matches,notes=[],lines=72,cost=144)
    return dict(schema=1,date=str(DAY),state='complete',source='https://www.sporttery.cn/ctzc/zcgg/',model='均衡版',budget=150,
                generated='2026-12-29T12:10:00',issues=[issue],notes=[])


class LotteryArchive(unittest.TestCase):
    def test_complete_manifest_and_budget(self):
        data=manifest();self.assertEqual(archive.validate_lottery(DAY,data)['issues'][0]['cost'],144)
        for mutate in (lambda x:x['issues'][0].update(cost=146),
                       lambda x:x['issues'][0]['matches'][0].update(choices=['1']),
                       lambda x:x['issues'][0]['matches'][0].update(forecast_at='2026-12-30 04:00')):
            bad=deepcopy(data);mutate(bad)
            with self.assertRaises(ValueError):archive.validate_lottery(DAY,bad)

    def test_append_keeps_existing_match_data_and_no_extra_pipe_rows(self):
        files={'README.md':'# 午报\n|比赛|\n|---|\n|甲|\n','status.json':json.dumps({'date':str(DAY),'matches':1}),'matches.csv':'original'}
        new=archive.append_lottery(DAY,files,json.dumps(manifest(),ensure_ascii=False))
        self.assertEqual(new['matches.csv'],'original');self.assertEqual(json.loads(new['status.json'])['matches'],1)
        self.assertEqual(sum(line.startswith('|') for line in new['README.md'].splitlines()),3)
        self.assertIn('72注 · 合计¥144',new['README.md'])
        twice=archive.append_lottery(DAY,new,new['lottery14.json']);self.assertEqual(twice['README.md'].count(archive.LOTTERY_BEGIN),1)

    def test_no_issue_has_no_visible_appendix(self):
        data=manifest();data.update(state='no_issue',issues=[])
        self.assertEqual(archive.lottery_section(archive.validate_lottery(DAY,data)),'')
        with TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'每日午报';folder.mkdir();other=root/'14场胜负彩';other.mkdir()
            (other/f'{DAY}.json').write_text(json.dumps(data),encoding='utf-8')
            self.assertIn('lottery14.json',archive.lottery_files(DAY,folder))

    def test_cloud_lottery_only_does_not_recompute_regular_report(self):
        def write(day):
            output=cloud.p.RESULTS/'14场胜负彩'/f'{day}.json';output.parent.mkdir(parents=True)
            output.write_text(json.dumps(manifest()),encoding='utf-8')
        with patch('cloud.archive.today',return_value=DAY),patch('cloud.p.now',return_value=datetime(2026,12,29,12,17)), \
             patch('cloud.noon.lottery14.run',side_effect=write),patch('cloud.noon.collect') as collect:
            files=cloud.generate(DAY,False,True)
        collect.assert_not_called();self.assertEqual(set(files),{'lottery14.json'})

    def test_local_priority_gate_retries_only_lottery_when_needed(self):
        class FixedDateTime(datetime):
            @classmethod
            def now(cls,tz=None):return datetime(2026,12,29,12,17,tzinfo=tz)
        existing={'status.json':'abc','README.md':'def','matches.csv':'1','matches.html':'2'}
        with TemporaryDirectory() as tmp:
            output=Path(tmp)/'output';summary=Path(tmp)/'summary'
            env={'GITHUB_EVENT_NAME':'schedule','TRIAL':'false','GITHUB_OUTPUT':str(output),'GITHUB_STEP_SUMMARY':str(summary)}
            with patch.dict(os.environ,env),patch('archive.datetime',FixedDateTime),patch('archive.state',return_value=(None,None,existing)):
                archive.check()
            self.assertEqual(output.read_text(),f'run=true\nday={DAY}\nlottery_only=true\n')
            output.write_text('')
            with patch.dict(os.environ,env),patch('archive.datetime',FixedDateTime),patch('archive.state',return_value=(None,None,existing)),patch('archive.lottery_state',return_value='complete'):
                archive.check()
            self.assertEqual(output.read_text(),f'run=false\nday={DAY}\nlottery_only=false\n')


if __name__=='__main__':unittest.main()
