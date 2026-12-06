"""New, real-data example; not the original paper reproduction."""
import argparse, json, random
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor
from bvibr import error_dispersion, search, summarize
from bvibr.models import TinyCNN


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='data'); p.add_argument('--output',default='runs/cifar10.json')
    p.add_argument('--budget',type=int,default=100000); p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--k',type=int,default=3); p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--train-size',type=int,default=2000); p.add_argument('--val-size',type=int,default=1000)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--eta',type=float,default=.5)
    p.add_argument('--iterations',type=int,default=5); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args()
    if min(a.k,a.repeats)<2 or min(a.train_size,a.val_size,a.epochs)<1 or a.train_size+a.val_size>50000: p.error('invalid K/repeats/epochs/split sizes')
    dataset=CIFAR10(a.data,train=True,download=True,transform=ToTensor())
    rng=np.random.default_rng(a.seed); order=rng.permutation(len(dataset)); val=Subset(dataset,order[:a.val_size]); train_ids=order[a.val_size:]
    val_loader=DataLoader(val,batch_size=128,shuffle=False)
    candidates=[(d,w) for d in (2,3,4) for w in (16,32,64)]
    def cost(c): return sum(x.numel() for x in TinyCNN(*c).parameters())
    raw={}
    def evaluate(c):
        records=[]
        for r in range(a.repeats):
            losses=[]; errors=[]
            for k in range(a.k):
                s=a.seed+1000*(r+1)+k; seed_all(s)
                idx=np.random.default_rng(s).choice(train_ids,a.train_size,replace=False)
                loader=DataLoader(Subset(dataset,idx),batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(s))
                model=TinyCNN(*c).to(a.device); opt=torch.optim.Adam(model.parameters(),lr=.001); criterion=nn.CrossEntropyLoss()
                for _ in range(a.epochs):
                    model.train()
                    for x,y in loader:
                        x,y=x.to(a.device),y.to(a.device); opt.zero_grad(); loss=criterion(model(x),y); loss.backward(); opt.step()
                model.eval(); total_loss=0.; n=0; mistakes=0; nv=0
                with torch.no_grad():
                    for x,y in loader:
                        x,y=x.to(a.device),y.to(a.device); total_loss+=criterion(model(x),y).item()*len(y); n+=len(y)
                    for x,y in val_loader:
                        x,y=x.to(a.device),y.to(a.device); mistakes+=(model(x).argmax(1)!=y).sum().item(); nv+=len(y)
                losses.append(total_loss/n); errors.append(mistakes/nv)
            m=error_dispersion(losses,errors); records.append(dict(train_losses=losses,validation_errors=errors,**asdict(m)))
        b=summarize([x['bias'] for x in records]); v=summarize([x['variance'] for x in records]); raw[str(c)]=dict(repeats=records,bias=b,variance=v,params=cost(c))
        from bvibr import Metrics
        return Metrics(b['mean'],v['mean'])
    def neighbors(c): return [x for x in candidates if (abs(x[0]-c[0])+abs((16,32,64).index(x[1])-(16,32,64).index(c[1])))<=1]
    def dist(x,y): return abs(x[0]-y[0])+abs((16,32,64).index(x[1])-(16,32,64).index(y[1]))
    result=search(candidates,evaluate,cost,a.budget,eta=a.eta,iterations=a.iterations,distance=dist,neighbors=neighbors)
    out=dict(config=vars(a),selected=result.selected,selected_params=cost(result.selected),reason=result.reason,trace=[asdict(x) for x in result.trace],measurements=raw)
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(out,indent=2));print('Selected:',result.selected,'Reason:',result.reason,'Saved:',path)

if __name__=='__main__': main()
