"""Minimal example with explicitly illustrative scores to show the callback API."""
from bvibr import Metrics, search
m={1:Metrics(1.4,.01),2:Metrics(1.0,.03),3:Metrics(.7,.08),4:Metrics(.5,.1)}
r=search(m,m.__getitem__,lambda x:x,3,initial=2,distance=lambda a,b:abs(a-b),eta=.5)
print(r)
