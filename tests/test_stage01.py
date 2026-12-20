"""Artificial-data tests: no PaySim transactions or holdout model scores."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import hashlib
import pandas as pd
from pipeline import stage0_audit as a, stage1_split as s
from pipeline.config import load, sha256
from pipeline.checkpoints import Checkpoints

class PipelineTests(unittest.TestCase):
    def test_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            e=Checkpoints(tmp,{'version':1},{'a':{'x'},'b':{'y'}},{'a':(), 'b':('a',)})
            e.run('a',lambda p:(p/'x').write_text('a'))
            e.run('b',lambda p:(p/'y').write_text('b'))
            self.assertTrue(e.verified('b'))
            e.run('a',lambda p:self.fail('Verified checkpoint reran'))
            (Path(tmp)/'a'/'x').write_text('changed')
            self.assertFalse(e.verified('b'))
            e.run('a',lambda p:(p/'x').write_text('a'))
            self.assertFalse(e.verified('b'))
            e.run('b',lambda p:(p/'y').write_text('b'))
            self.assertTrue(e.verified('b'))

    def test_artificial_audit_and_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); raw=root/'artificial.csv'; parent=root/'stage0'; run=root/'stage1'
            records=[]
            for lo,hi in s.SPLITS.values():
                for i in range(4):
                    records.append([lo,'CASH_OUT',0,'C'+str(len(records)),0,0,'D',0,0,1,0])
                records.append([lo,'TRANSFER',250001.25,'C'+str(len(records)),0,0,'D',0,0,0,0])
                records.append([hi,'PAYMENT',1.25,'C'+str(len(records)),2,0.75,'D',0,0,0,0])
            d=pd.DataFrame(records,columns=a.COLUMNS)
            d.to_csv(raw,index=False)
            for name in a.NAMES[:-1]: (parent/name).mkdir(parents=True)
            with patch.multiple(a,RAW=raw,SOURCE_HASH=sha256(raw),_DF=None,create=True):
                for name,fn in zip(a.NAMES,[a.integrity,a.duplicate_ids,a.distribution,a.flag_rule,a.balance]):
                    fn(parent/name)
            self.assertEqual(load(parent/'01_integrity'/'integrity.json')['fraud'],16)
            self.assertEqual(load(parent/'04_flag_rule'/'flag_rule.json')['hypothetical_rule_count'],4)
            self.assertEqual(load(parent/'02_duplicates_ids'/'duplicates_ids.json')['exact_parsed_duplicate_rows_after_first'],0)
            refs={}
            for name,(lo,hi) in s.SPLITS.items():
                q=d.loc[d.step.between(lo,hi)&d.type.isin(s.KEEP)].copy()
                q['source_row_id']=q.index
                refs[name]=hashlib.sha256(q[s.MODEL_COLUMNS+s.META_COLUMNS].to_csv(index=False,header=False,lineterminator='\n').encode()).hexdigest()
            for name in s.NAMES: (run/name).mkdir(parents=True)
            with patch.multiple(s,RAW=raw,PARENT=parent,RUN=run,SOURCE_HASH=sha256(raw),AUDIT={'rows':len(d),'fraud':16,'step_max':743},PLAN={},CHUNK=3,COUNTS={n:(5,4) for n in s.SPLITS},RECORD_HASHES=refs,create=True):
                s.profile(run/'01_profile')
                s.export(run/'02_export')
                s.validate(run/'03_validate')
                s.summary(run/'04_summary')
                self.assertTrue(load(run/'03_validate'/'partition_validation.json')['exact_parsed_row_content_match'])
                path=run/'02_export'/'train.csv'
                q=pd.read_csv(path); q.loc[q.type.eq('TRANSFER'),'amount']=250002.25; q.to_csv(path,index=False)
                with self.assertRaisesRegex(RuntimeError,'Exact parsed row content'):
                    s.validate(run/'03_validate')

if __name__=='__main__':
    unittest.main()
