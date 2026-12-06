"""Explicit empirical proxies, with separate variance definitions."""
import numpy as np
from scipy.stats import t
from .core import Metrics


def error_dispersion(train_losses, heldout_errors):
    """Mean train loss and population variance of K held-out error rates."""
    a,b=np.asarray(train_losses,float),np.asarray(heldout_errors,float)
    if a.ndim!=1 or b.shape!=a.shape or len(a)<2 or not np.isfinite(a).all() or not np.isfinite(b).all() or (a<0).any() or (b<0).any() or (b>1).any():
        raise ValueError('expected paired finite losses and error rates for K>=2')
    return Metrics(float(a.mean()),float(b.var(ddof=0)))


def predictive_dispersion(probabilities):
    """Confidence and predictive-dispersion proxy: confidence loss of mean and probability dispersion.

    Not label-aware bias or an exact classification error decomposition.
    Shape [K,N,C], same example order for all models.
    """
    p=np.asarray(probabilities,float)
    if p.ndim!=3 or min(p.shape)<1 or p.shape[0]<2 or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(axis=2),1,atol=1e-5):
        raise ValueError('expected normalized probabilities [K,N,C], K>=2')
    mean=p.mean(axis=0)
    return Metrics(float(-np.log(mean.max(axis=1)).mean()),float(((p-mean)**2).sum(axis=2).mean()))


def summarize(repeats, level=.95):
    """Student t interval across independent complete estimator repeats (R>=2)."""
    x=np.asarray(repeats,float)
    if x.ndim!=1 or len(x)<2 or not np.isfinite(x).all() or not 0<level<1: raise ValueError('need R>=2 finite independent estimates and valid level')
    mean=float(x.mean()); sd=float(x.std(ddof=1)); half=float(t.ppf((1+level)/2,len(x)-1)*sd/np.sqrt(len(x)))
    return dict(n=len(x),mean=mean,std=sd,ci=[mean-half,mean+half])
