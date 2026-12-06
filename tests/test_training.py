import tempfile
import unittest
from pathlib import Path
try:
    import torch
    from torch.utils.data import TensorDataset
    from bvibr.models import TinyMLP
    from bvibr.training import ClassificationEvaluator, TrainingConfig
except ImportError:
    torch = None

@unittest.skipIf(torch is None, "PyTorch not installed")
class TrainingTests(unittest.TestCase):
    def test_full_adapter(self):
        torch.set_num_threads(1)
        x=torch.arange(64*16,dtype=torch.float32).reshape(16,64)/1024
        y=torch.arange(16)%2
        train=TensorDataset(x[:10],y[:10]); val=TensorDataset(x[10:13],y[10:13]); test=TensorDataset(x[13:],y[13:])
        cfg=TrainingConfig(epochs=1,k=2,repeats=2,train_size=6,batch_size=3)
        task=ClassificationEvaluator(lambda c:TinyMLP(*c,num_classes=2),train,val,cfg)
        m=task((1,4)); self.assertGreaterEqual(m.bias,0);self.assertGreaterEqual(m.variance,0)
        self.assertEqual(len(task.records[(1,4)]['repeats']),2)
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'model.pt'; score=task.export_selected((1,4),f,test=test)
            saved=torch.load(f,weights_only=True); model=TinyMLP(*saved['candidate'],num_classes=2); model.load_state_dict(saved['state_dict'])
            self.assertAlmostEqual(task.score(model,test)['accuracy'],score['accuracy'])
    def test_invalid_config(self):
        with self.assertRaises(ValueError): TrainingConfig(k=1)
