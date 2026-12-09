"""验证协议中会影响结论的行为，而非仅检查代码可调用。"""
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import DEFAULT_DATA, apply_mask, load_arrays, make_loaders, nested_indices
from explain import attention_rollout, display_map, grad_cam, select_cases
from infer import fit_temperature, load_checkpoint, write_predictions
from models import build_model
from train import lr_factor
from utils import metrics, set_seed


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_model_sizes_attention_and_reference_forward(self):
        reference = DEFAULT_DATA.parent/'baselines.py'
        spec = importlib.util.spec_from_file_location('course_reference', reference)
        ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
        for name, cls, count in [('mlp', ref.SmallMLP,670983),('cnn',ref.SmallCNN,646807),('vit',ref.SmallViT,543879)]:
            set_seed(0); ours=build_model(name).eval()
            set_seed(0); theirs=cls().eval()
            self.assertEqual(sum(p.numel() for p in ours.parameters()), count)
            x=torch.randn(2,3,28,28)
            with torch.no_grad():
                self.assertTrue(torch.equal(ours(x),theirs(x)),name)
            if name=='vit':
                with torch.no_grad():
                    a, weights=ours(x,return_attention=True)
                    self.assertEqual(len(weights),4)
                    self.assertEqual(tuple(weights[0].shape),(2,4,50,50))
                    self.assertLess(float((a-ours(x)).abs().max()),1e-5)

    def test_recall_not_f1_and_majority(self):
        y=np.array([0,0,1,1,2,3,4,5,6])
        probs=np.eye(7)[[0,1,1,1,2,3,4,5,6]]
        m=metrics(probs,y)
        self.assertEqual(m['per_class_recall'][0],.5)
        self.assertEqual(m['per_class_recall'][1],1.)
        y=load_arrays()['test_y']; p=np.zeros((len(y),7));p[:,5]=1
        m=metrics(p,y)
        self.assertAlmostEqual(m['acc'],1341/2005)
        self.assertAlmostEqual(m['bacc'],1/7)
        self.assertAlmostEqual(m['auc_ovr'],.5)

    def test_nested_subsets_and_masks(self):
        y=load_arrays()['train_y']; previous=set()
        for f in [.1,.25,.5,1.]:
            ids=nested_indices(y,f)
            self.assertTrue(previous.issubset(set(ids)))
            self.assertEqual(set(y[ids]),set(range(7)));previous=set(ids)
        x=torch.ones(3,28,28)
        self.assertTrue(torch.equal(apply_mask(x,'center')+apply_mask(x,'border'),x))
        self.assertEqual(float(apply_mask(x,'center').sum()),3*400)

    def test_reference_augmentation_and_loader_rng(self):
        spec=importlib.util.spec_from_file_location('ref',DEFAULT_DATA.parent/'baselines.py')
        ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
        arrays=load_arrays()
        for name, cls in [('mlp',ref.SmallMLP),('cnn',ref.SmallCNN),('vit',ref.SmallViT)]:
            set_seed(1);loaders,_=make_loaders(arrays,workers=0);model=build_model(name)
            batch=next(iter(loaders[0]))
            set_seed(1)
            ds=ref.Derma(arrays['train_x'],arrays['train_y'],True)
            tr=torch.utils.data.DataLoader(ds,batch_size=128,shuffle=True,num_workers=0,drop_last=True,pin_memory=True)
            _=torch.utils.data.DataLoader(ref.Derma(arrays['val_x'],arrays['val_y']),batch_size=256,num_workers=0)
            _=torch.utils.data.DataLoader(ref.Derma(arrays['test_x'],arrays['test_y']),batch_size=256,num_workers=0)
            other=cls();expected=next(iter(tr))
            self.assertTrue(torch.equal(batch[0],expected[0]),name)
            self.assertTrue(torch.equal(batch[1],expected[1]),name)

    def test_rollout_residual_and_order(self):
        a=torch.tensor([[[[.8,.2],[.1,.9]]]])
        b=torch.tensor([[[[.4,.6],[.7,.3]]]])
        eye=torch.eye(2)
        expected=((b[:,0]+eye)/2)@((a[:,0]+eye)/2)
        actual=attention_rollout([a,b])
        self.assertTrue(torch.allclose(actual,expected))
        self.assertTrue(torch.allclose(actual.sum(-1),torch.ones(1,2)))
        self.assertTrue(np.array_equal(display_map(torch.ones(7,7)),np.zeros((28,28))))

    def test_cam_gap_conservation_and_hooks_removed(self):
        model=build_model('cnn').eval()
        before=len(model.stage3._forward_hooks)
        grid,_,checks=grad_cam(model,torch.randn(1,3,28,28))
        self.assertEqual(tuple(grid.shape),(7,7))
        self.assertEqual(checks['relu_max_error'],0.)
        self.assertLess(checks['gap_logit_conservation_error'],1e-5)
        self.assertEqual(len(model.stage3._forward_hooks),before)

    def test_temperature_and_csv(self):
        logits=torch.tensor([[8.,0.,0.,0.,0.,0.,0.]]*6+[[0.,8.,0.,0.,0.,0.,0.]]*4)
        y=np.array([0,0,0,0,1,1,1,1,0,0])
        t=fit_temperature(logits,y)
        before=torch.nn.functional.cross_entropy(logits,torch.tensor(y))
        after=torch.nn.functional.cross_entropy(logits/t,torch.tensor(y))
        self.assertGreater(t,1.);self.assertLessEqual(after,before)
        with tempfile.TemporaryDirectory() as folder:
            a,b=Path(folder)/'a.csv',Path(folder)/'b.csv'
            p=logits.softmax(1).numpy();write_predictions(a,p);write_predictions(b,p)
            self.assertEqual(a.read_bytes(),b.read_bytes())
            self.assertIn('prob_mel',a.read_text())

    def test_schedule_and_position_ablation(self):
        self.assertAlmostEqual(lr_factor(0,100,10),.1)
        self.assertAlmostEqual(lr_factor(9,100,10),1.)
        self.assertAlmostEqual(lr_factor(100,100,10),0.)
        m=build_model('vit',{'no_position':True})
        self.assertFalse(m.pos_embed.requires_grad)
        self.assertEqual(float(m.pos_embed.abs().sum()),0.)

    def test_report_generation_with_temporary_fixtures(self):
        # 只在临时目录构造测试夹具，绝不把夹具写成正式结果。
        from ablations import specifications
        from reporting import generate
        from utils import save_json, risk_curve, calibration_bins
        y=load_arrays()['test_y'];p=np.zeros((len(y),7));p[:,5]=1
        result=metrics(p,y)
        result.update(seed=0,params=1,seconds=1.,mean_epoch_seconds=.5,
                      peak_memory_bytes_sampled=1024,peak_cuda_bytes=None)
        inferred=dict(result,temperature=1.,calibrated=metrics(p,y),images_per_second=1.,
                      risk_curve=risk_curve(p,y),reliability=calibration_bins(p,y))
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for model in ['mlp','cnn','vit']:
                for s in range(3):
                    key=f'{model}_s{s}';r=dict(result,model=model,seed=s)
                    save_json(root/'runs'/key/'result.json',r)
                    (root/'runs'/key/'log.csv').write_text('epoch,train_loss,val_acc,val_macro_f1,lr,seconds\n1,1,.5,.2,.001,.5\n')
                    save_json(root/'preds'/f'{key}.metrics.json',inferred)
            save_json(root/'figures/ablations.json',
                      {key:dict(result,model=model) for key,model,_ in specifications()})
            for model in ['cnn','vit']:
                save_json(root/'figures'/f'attribution_{model}'/'cases.json', {'cases':[]})
            save_json(root/'figures/attribution_cnn/zero_input_checks.json',{})
            checks=generate(root,DEFAULT_DATA.parent/'baseline_scores.json')
            self.assertEqual(len(checks),9)
            self.assertIn('单轮', (root/'report.md').read_text(encoding='utf-8'))
            self.assertTrue((root/'figures/data_curve.png').exists())


if __name__=='__main__':
    unittest.main()
