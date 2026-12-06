"""End-to-end TinyCNN architecture search on CIFAR-10."""
import argparse, json
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Subset
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor
from bvibr import search
from bvibr.models import TinyCNN
from bvibr.training import ClassificationEvaluator, TrainingConfig


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='data'); p.add_argument('--output',default='runs/cifar10')
    p.add_argument('--budget',type=int,default=100000); p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--final-epochs',type=int,default=10); p.add_argument('--k',type=int,default=3)
    p.add_argument('--repeats',type=int,default=2); p.add_argument('--train-size',type=int,default=2000)
    p.add_argument('--val-size',type=int,default=1000); p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--eta',type=float,default=.5)
    p.add_argument('--iterations',type=int,default=5); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args()
    if a.val_size<1 or a.train_size+a.val_size>50000: p.error('invalid split sizes')
    dataset=CIFAR10(a.data,train=True,download=True,transform=ToTensor())
    order=np.random.default_rng(a.seed).permutation(len(dataset)); val=Subset(dataset,order[:a.val_size].tolist()); train=Subset(dataset,order[a.val_size:].tolist())
    cfg=TrainingConfig(epochs=a.epochs,k=a.k,repeats=a.repeats,train_size=a.train_size,batch_size=a.batch_size,seed=a.seed,device=a.device)
    task=ClassificationEvaluator(lambda c:TinyCNN(*c),train,val,cfg)
    widths=(16,32,64); candidates=[(d,w) for d in (2,3,4) for w in widths]
    def dist(x,y): return abs(x[0]-y[0])+abs(widths.index(x[1])-widths.index(y[1]))
    result=search(candidates,task,task.cost,a.budget,eta=a.eta,iterations=a.iterations,distance=dist,neighbors=lambda c:[x for x in candidates if dist(c,x)<=1])
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    test=CIFAR10(a.data,train=False,download=True,transform=ToTensor())
    score=task.export_selected(result.selected,out/'model.pt',test=test,epochs=a.final_epochs)
    report=dict(config=vars(a),training_config=asdict(cfg),selected=result.selected,selected_params=task.cost(result.selected),reason=result.reason,
                trace=[asdict(x) for x in result.trace],measurements={str(k):v for k,v in task.records.items()},test=score)
    (out/'search.json').write_text(json.dumps(report,indent=2));print('Selected:',result.selected,'Reason:',result.reason,'Artifacts:',out)

if __name__=='__main__': main()
