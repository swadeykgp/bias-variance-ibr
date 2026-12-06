import unittest
import numpy as np
from bvibr import Metrics,search,error_dispersion,predictive_dispersion,summarize

class Tests(unittest.TestCase):
    def test_budget_cache(self):
        calls=[]
        def ev(x): calls.append(x);return Metrics(4-x,x/10)
        r=search([1,2,3,4],ev,lambda x:x,3,initial=2,distance=lambda a,b:abs(a-b))
        self.assertLessEqual(r.selected,3);self.assertEqual(len(calls),len(set(calls)));self.assertNotIn(4,calls)
        for s in r.trace:self.assertLessEqual(s.selected,3)
    def test_endpoints(self):
        m={1:Metrics(2,0),2:Metrics(1,1)}
        for eta,expected in [(0,1),(1,2)]:
            self.assertEqual(search(m,m.__getitem__,lambda x:x,2,eta=eta).selected,expected)
    def test_no_feasible(self):
        with self.assertRaises(ValueError):search([2],lambda x:Metrics(1,1),lambda x:x,1)
    def test_estimators(self):
        m=error_dispersion([1,3],[0,.2]);self.assertAlmostEqual(m.bias,2);self.assertAlmostEqual(m.variance,.01)
        p=np.array([[[.8,.2]],[[.4,.6]]]);m=predictive_dispersion(p);self.assertAlmostEqual(m.bias,-np.log(.6));self.assertAlmostEqual(m.variance,.08)
        self.assertEqual(summarize([1,1,1])['ci'],[1,1])
        with self.assertRaises(ValueError):summarize([1])
    def test_model(self):
        try: import torch
        except ImportError: self.skipTest("PyTorch not installed")
        import torch
        from bvibr.models import TinyCNN
        self.assertEqual(tuple(TinyCNN(2,16)(torch.zeros(2,3,32,32)).shape),(2,10))

if __name__=='__main__':unittest.main()
