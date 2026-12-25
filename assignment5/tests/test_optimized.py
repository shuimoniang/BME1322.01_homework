"""正式项目特有的复现与验收约束。"""
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ablations import CNN_CONFIG, specifications
from models import build_model
from infer import strict_risk_curve
from explain import grad_cam
from data import EpochBatches


class OptimizedTests(unittest.TestCase):
    def test_cnn_architecture_and_probes(self):
        net=build_model('cnn',CNN_CONFIG).eval()
        self.assertEqual(sum(p.numel() for p in net.parameters()),646807)
        for _,model,cfg in specifications():
            if model=='cnn':
                self.assertEqual(cfg['model_config'],CNN_CONFIG)
        grid,_,checks=grad_cam(net,torch.randn(1,3,28,28))
        self.assertEqual(tuple(grid.shape),(7,7))
        self.assertLess(checks['gap_logit_conservation_error'],1e-5)

    def test_exactly_ten_percent_is_excluded(self):
        p=np.tile([.9,.1],(10,1))
        y=np.zeros(10,dtype=int)
        y[-1]=1
        self.assertEqual(strict_risk_curve(p,y)['max_coverage_risk_10'],.9)

    def test_training_restores_cpu_mask_on_failure(self):
        import psutil
        import train
        if len(train.performance_cpus()) < 4 or torch.cuda.is_available():
            self.skipTest('仅在 Windows 混合核心 CPU 上测试')
        original = psutil.Process().cpu_affinity()

        @train.pin_training
        def fail():
            self.assertTrue(set(psutil.Process().cpu_affinity()) <= set(original))
            raise ValueError('test')

        with self.assertRaises(ValueError):
            fail()
        self.assertEqual(original, psutil.Process().cpu_affinity())

    def test_split_batch_boundaries(self):
        from data import SplitBatches
        batches = SplitBatches([range(n) for n in (7007,1003,2005)])
        batches.samplers[0].seed = None
        for split,count,last in [(0,54,128),(1,4,235),(2,8,213)]:
            batches.split=split
            rows=list(batches)
            self.assertEqual(len(rows),count)
            self.assertEqual(len(rows[-1]),last)
            self.assertTrue(all(k==split for row in rows for k,_ in row))
            if split:
                self.assertEqual([i for row in rows for _,i in row],list(range((count-1)*256+last)))

    def test_epoch_batch_tags(self):
        batches=EpochBatches(range(5),2,True)
        batches.seed=None
        self.assertEqual(list(batches),[[0,1],[2,3]])
        batches.seed=43
        self.assertEqual(list(batches),[[(43,0),(43,1)],[(43,2),(43,3)]])
