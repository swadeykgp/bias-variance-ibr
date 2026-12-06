"""Reusable PyTorch classification adapter for candidate evaluation and export."""
from dataclasses import asdict, dataclass
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from .core import Metrics
from .estimators import error_dispersion, summarize


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 3
    k: int = 3
    repeats: int = 2
    train_size: int = 500
    batch_size: int = 64
    lr: float = 0.001
    seed: int = 42
    device: str = 'cpu'

    def __post_init__(self):
        if min(self.k, self.repeats) < 2 or min(self.epochs, self.train_size, self.batch_size) < 1 or not np.isfinite(self.lr) or self.lr <= 0 or not 0 <= self.seed < 2**32:
            raise ValueError('Require K,R >= 2, positive epochs, sizes and learning rate, and valid seed')


def seed_all(seed):
    random.seed(seed); np.random.seed(seed % 2**32); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


class ClassificationEvaluator:
    """A callable for search(): fresh models, paired subset seeds, fixed validation data.

    Inputs must be disjoint map-style datasets yielding (input, integer class).
    The factory accepts a candidate descriptor and returns a fresh nn.Module.
    """
    def __init__(self, factory, train, validation, config=TrainingConfig()):
        if len(train) < config.train_size or len(validation) < 1:
            raise ValueError('Training subset or validation size is invalid')
        self.factory, self.train, self.validation, self.config = factory, train, validation, config
        self.records = {}

    def cost(self, candidate):
        return parameter_count(self.factory(candidate))

    def _loader(self, data, shuffle=False, seed=0):
        return DataLoader(data, batch_size=self.config.batch_size, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(seed))

    def fit(self, candidate, data, seed, epochs=None):
        cfg = self.config
        seed_all(seed)
        model = self.factory(candidate).to(cfg.device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        loss_fn = nn.CrossEntropyLoss()
        loader = self._loader(data, True, seed)
        for _ in range(cfg.epochs if epochs is None else epochs):
            model.train()
            for x, y in loader:
                x, y = x.to(cfg.device), y.to(cfg.device).long()
                opt.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); opt.step()
        return model

    @torch.no_grad()
    def score(self, model, data):
        model.eval(); n = 0; loss = 0.; mistakes = 0
        for x, y in self._loader(data):
            x, y = x.to(self.config.device), y.to(self.config.device).long()
            logits = model(x)
            loss += nn.functional.cross_entropy(logits, y, reduction='sum').item()
            mistakes += (logits.argmax(1) != y).sum().item(); n += len(y)
        if not n: raise ValueError('Cannot evaluate empty dataset')
        return {'loss': loss / n, 'error': mistakes / n, 'accuracy': 1 - mistakes / n}

    def __call__(self, candidate):
        cfg = self.config; records = []
        for r in range(cfg.repeats):
            losses, errors = [], []
            for k in range(cfg.k):
                seed = cfg.seed + 1 + r * cfg.k + k
                ids = np.random.default_rng(seed).choice(len(self.train), cfg.train_size, replace=False)
                subset = Subset(self.train, ids.tolist())
                model = self.fit(candidate, subset, seed)
                losses.append(self.score(model, subset)['loss'])
                errors.append(self.score(model, self.validation)['error'])
            metrics = error_dispersion(losses, errors)
            records.append(dict(train_losses=losses, validation_errors=errors, **asdict(metrics)))
        b = summarize([x['bias'] for x in records]); v = summarize([x['variance'] for x in records])
        self.records[candidate] = dict(repeats=records, bias=b, variance=v, params=self.cost(candidate))
        return Metrics(b['mean'], v['mean'])

    def export_selected(self, candidate, path, *, test=None, epochs=None):
        """Retrain on the training pool; save CPU state_dict and optional independent test score."""
        if epochs is not None and epochs < 1: raise ValueError('epochs must be positive')
        model = self.fit(candidate, self.train, self.config.seed + self.config.k * self.config.repeats + 1, epochs)
        score = None if test is None else self.score(model, test)
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({ 'state_dict': {k: v.detach().cpu() for k,v in model.state_dict().items()},
                     'candidate': candidate, 'training_config': asdict(self.config),
                     'final_epochs': self.config.epochs if epochs is None else epochs }, path)
        return score
