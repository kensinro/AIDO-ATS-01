import unittest
from dataclasses import replace
from gate import *

def fixture(n=1000):
    return [Record(str(i),q,'selection',80 if q==20 else 95,100,30 if q==20 else 80,100,80 if q==20 else 10,100,20 if q==20 else 5,10 if q==20 else 20+q/10) for i in range(n) for q in Q]
class Tests(unittest.TestCase):
    def check(self,rows,reason): self.assertEqual(select(rows,independence_attested=True)['reason'],reason)
    def test_positive(self): self.assertEqual(select(fixture(),independence_attested=True)['quota'],15)
    def test_no_attestation(self): self.assertEqual(select(fixture())['status'],'ABSTAIN')
    def test_small(self): self.check(fixture(4),'insufficient clusters')
    def test_duplicate(self): r=fixture();self.check(r+[r[0]],'invalid or duplicate key')
    def test_outer(self): r=fixture();r[0]=replace(r[0],phase='test');self.check(r,'non-calibration record')
    def test_missing(self): self.check(fixture()[1:],'incomplete candidate grid')
    def test_zero_denom(self): r=[replace(x,moderate_n=0,moderate_hits=0) for x in fixture()];self.check(r,'undefined denominator')
    def test_zero_rev(self): self.check([replace(x,reversals=0) for x in fixture()],'zero baseline reversals')
    def test_mismatch(self): r=fixture();r[0]=replace(r[0],moderate_n=101);self.check(r,'unpaired denominators')
    def test_nan(self): r=fixture();r[0]=replace(r[0],other=float('nan'));self.check(r,'invalid metric')
    def test_bad_counts(self): r=fixture();r[0]=replace(r[0],moderate_hits=101);self.check(r,'invalid metric')
    def test_harm(self): self.check([replace(x,moderate_hits=40) if x.quota!=20 else x for x in fixture()],'no simultaneous certificate')
    def test_no_gain(self): self.check([replace(x,severe_hits=30) for x in fixture()],'no simultaneous certificate')
    def test_alert_harm(self): self.check([replace(x,other=21) if x.quota!=20 else x for x in fixture()],'no simultaneous certificate')
    def test_reversal_harm(self): self.check([replace(x,reversals=90) if x.quota!=20 else x for x in fixture()],'no simultaneous certificate')
    def test_order(self): r=fixture();self.assertEqual(select(r,independence_attested=True),select(r[::-1],independence_attested=True))
if __name__=='__main__': unittest.main(verbosity=2)
