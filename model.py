"""A single causal attention block. Only the final query is needed per prefix."""
import torch
from torch import nn
import torch.nn.functional as F


class NextBasket(nn.Module):
    def __init__(self, items, length, temporal, dim=32, heads=2):
        super().__init__()
        self.heads = heads
        self.temporal = temporal
        self.emb = nn.Embedding(items, dim, padding_idx=0)
        self.pos = nn.Embedding(length, dim)
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3*dim)
        self.out = nn.Linear(dim,dim)
        self.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2*dim),
                                nn.GELU(), nn.Linear(2*dim,dim))
        self.final = nn.LayerNorm(dim)
        self.classifier = nn.Linear(dim, items-1)
        self.raw_decay = nn.Parameter(torch.tensor([-2.0]*heads), requires_grad=temporal)

    def forward(self, pooled, age, valid):
        b, n, d = pooled.shape
        x = pooled + self.pos(torch.arange(n,device=pooled.device))
        # Ignore empty timestamp groups when choosing the last query.
        last = (valid.long() * torch.arange(n,device=x.device)).amax(1)
        batch = torch.arange(b,device=x.device)
        q,k,v = self.qkv(self.norm(x)).view(b,n,3,self.heads,-1).unbind(2)
        logits = (q[batch,last,None]*k).sum(-1) / (d/self.heads)**0.5
        if self.temporal:
            logits = logits - torch.log1p(age.unsqueeze(-1))*F.softplus(self.raw_decay)
        weights = logits.masked_fill(~valid.unsqueeze(-1), -1e9).softmax(1)
        context = (weights.unsqueeze(-1)*v).sum(1).reshape(b,d)
        z = x[batch,last] + self.out(context)
        return self.classifier(self.final(z + self.ff(z)))
