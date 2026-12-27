import unittest,json
from pathlib import Path
import numpy as np
from burst_layout import *
from weighted_audit import weighted_score,direct
from multi_channel_layout import shape_panels
P=Path(__file__).parent
class Tests(unittest.TestCase):
    def setUp(self):self.cols,_=load_code(P/'frozen-incumbent.json')
    def test_exact_oracles(self):
        for regions in (np.array([[0,1,2],[4,5,6]],np.int16),np.array([[0,1,4,8],[0,2,7,9]],np.int16)):
            self.assertEqual(independent(self.cols,regions),syndromic_score(self.cols,regions))
            for n,d in ((1,10),(1,4),(1,2)):
                self.assertEqual(weighted_score(self.cols,regions,n,d),direct(self.cols,regions,n,d))
    def test_layout_permutation(self):
        for filename in ('results.json','robust-results.json','multi-results.json'):
            x=json.loads((P/filename).read_text());a=np.array(x['site_to_code']);self.assertEqual(sorted(a.tolist()),list(range(64)))
            # Each physical coordinate error column is only permuted; all
            # iid w-1 syndrome/logical labels retained exactly; arbitrary
            # weights follow by the induced bijection.
            self.assertEqual(sorted(self.cols.tolist()),sorted(self.cols[a].tolist()))
    def test_pinned_audit(self):
        x=json.loads((P/'multi-results.json').read_text());p=np.array(x['site_to_code'])
        for row,panel in zip(x['panels'][::3],list(panels())+shape_panels()):
            self.assertEqual(row['regions'],len(panel))
            self.assertEqual(row['source'],weighted_score(self.cols,panel,1,10)[0])
            self.assertEqual(row['proposed'],weighted_score(self.cols[p],panel,1,10)[0])
    def test_negative_control(self):
        x=json.loads((P/'multi-results.json').read_text());blind=[r for r in x['panels'] if r['panel'].startswith('blind')]
        self.assertTrue(any(r['relative_reduction']<0 for r in blind))
        self.assertTrue(any(r['relative_reduction']>0 for r in blind))
if __name__=='__main__':unittest.main()
