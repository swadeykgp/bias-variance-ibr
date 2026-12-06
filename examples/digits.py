"""Offline end-to-end architecture search on scikit-learn's handwritten digits."""
import argparse
from pathlib import Path
import json
from dataclasses import asdict
import torch
from torch.utils.data import TensorDataset
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from bvibr import search
from bvibr.models import TinyMLP
from bvibr.training import ClassificationEvaluator, TrainingConfig


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='runs/digits'); p.add_argument('--budget',type=int,default=5000)
    p.add_argument('--epochs',type=int,default=3); p.add_argument('--final-epochs',type=int,default=10)
    p.add_argument('--k',type=int,default=3); p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--train-size',type=int,default=500); p.add_argument('--eta',type=float,default=.5)
    p.add_argument('--iterations',type=int,default=5); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cpu'); a=p.parse_args()
    torch.set_num_threads(1)
    x,y=load_digits(return_X_y=True); x=x.astype('float32')/16
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.2,stratify=y,random_state=a.seed)
    x_train,x_val,y_train,y_val=train_test_split(x_train,y_train,test_size=.25,stratify=y_train,random_state=a.seed)
    def dataset(x,y): return TensorDataset(torch.tensor(x),torch.tensor(y,dtype=torch.long))
    cfg=TrainingConfig(epochs=a.epochs,k=a.k,repeats=a.repeats,train_size=a.train_size,seed=a.seed,device=a.device)
    task=ClassificationEvaluator(lambda c:TinyMLP(*c),dataset(x_train,y_train),dataset(x_val,y_val),cfg)
    widths=(16,32,64); candidates=[(d,w) for d in (1,2,3) for w in widths]
    def distance(a,b): return abs(a[0]-b[0])+abs(widths.index(a[1])-widths.index(b[1]))
    result=search(candidates,task,task.cost,a.budget,eta=a.eta,iterations=a.iterations,
                  distance=distance,neighbors=lambda c:[x for x in candidates if distance(c,x)<=1])
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    test=task.export_selected(result.selected,out/'model.pt',test=dataset(x_test,y_test),epochs=a.final_epochs)
    report=dict(config=vars(a),training_config=asdict(cfg),selected=result.selected,selected_params=task.cost(result.selected),
                reason=result.reason,trace=[asdict(s) for s in result.trace],measurements={str(k):v for k,v in task.records.items()},test=test)
    (out/'search.json').write_text(json.dumps(report,indent=2))
    print('Selected:',result.selected,'parameters:',report['selected_params'],'stop:',result.reason)
    print('Independent test:',test,'\nArtifacts:',out)

if __name__=='__main__': main()
