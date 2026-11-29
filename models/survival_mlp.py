"""Tabular MLP with learned categorical embeddings and a censored log-normal loss."""

import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from torch import nn

from survival_aft import CATEGORICAL, CONTINUOUS, LogNormalAFT


class SurvivalNetwork(nn.Module):
    def __init__(self, category_sizes, width):
        super().__init__()
        # Index zero is reserved for a category unseen during fitting.
        self.embeddings = nn.ModuleList(
            nn.Embedding(size + 1, 2, padding_idx=0) for size in category_sizes
        )
        self.layers = nn.Sequential(
            nn.Linear(len(CONTINUOUS) + 2 * len(category_sizes), width),
            nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1),
        )

    def forward(self, numeric, categories):
        embedded = [layer(categories[:, i]) for i, layer in enumerate(self.embeddings)]
        return self.layers(torch.cat([numeric, *embedded], dim=1)).squeeze(1)


class MLPAFT(LogNormalAFT):
    def __init__(self, width=16, scale=1.0):
        self.width = width
        self.scale = scale

    def _inputs(self, X):
        numeric = self.numeric_.transform(X[CONTINUOUS])
        codes = self.categories_.transform(X[CATEGORICAL].fillna(-1)) + 1
        return torch.tensor(numeric, dtype=torch.float32), torch.tensor(codes, dtype=torch.long)

    def fit(self, X, y):
        self.numeric_ = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        self.numeric_.fit(X[CONTINUOUS])
        self.categories_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        self.categories_.fit(X[CATEGORICAL].fillna(-1))
        numeric, codes = self._inputs(X)
        self.center_ = np.median(np.log(y["time"]))
        target = torch.tensor(np.log(y["time"]) - self.center_, dtype=torch.float32)
        event = torch.tensor(y["event"].copy())
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.network_ = SurvivalNetwork([len(v) for v in self.categories_.categories_], self.width)
        optimizer = torch.optim.AdamW(self.network_.parameters(), lr=0.005, weight_decay=0.02)
        for _ in range(80):
            z = (target - self.network_(numeric, codes)) / self.scale
            # Constants in the event log-density are fixed within a fit.
            loss = torch.where(event, 0.5 * z.square(), -torch.special.log_ndtr(-z)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return self

    def predict_log_time(self, X):
        with torch.no_grad():
            return self.center_ + self.network_(*self._inputs(X)).numpy().astype(float)
