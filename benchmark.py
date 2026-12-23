"""Run a paired temporal attention experiment on MovieLens 1M."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import Events, SCHEDULES, load
from model import NextBasket


def expand(start, count):
    """Flatten variable-length contiguous ranges, returning row IDs and indices."""
    offsets = count.cumsum() - count
    row = np.repeat(np.arange(len(count)), count)
    return row, np.arange(len(row)) + (start-offsets)[row]


def encode(net, e, h):
    # Convert 1-based history IDs to 0-based groups. Filter out unknown movies.
    g = (h-1).clip(min=0)
    counts = np.where(h, e.size[g], 0).ravel()
    row, idx = expand(e.offset[g].ravel(), counts)
    items = e.item[idx]
    offsets = torch.from_numpy(counts.cumsum()-counts)
    pooled = F.embedding_bag(torch.from_numpy(items), net.emb.weight, offsets,
                             mode="mean", padding_idx=0)
    times = np.where(h, e.time[g], 0)
    age = (times.max(1,keepdims=True)-times).astype('float32')/3600
    return net(pooled.view(*h.shape,-1), torch.from_numpy(age), torch.from_numpy(h>0))


def batches(ids, size=512):
    for start in range(0,len(ids),size):
        yield ids[start:start+size]


def train_epoch(net, optimizer, e, targets, histories, rng):
    net.train()
    losses = []
    for ids in batches(rng.permutation(len(targets))):
        groups = targets[ids]
        logits = encode(net,e,histories[ids])
        row, idx = expand(e.offset[groups], e.size[groups])
        # Each basket receives equal weight, split uniformly over its movies.
        nll = -logits.log_softmax(1)[row,e.item[idx]-1]
        loss = (nll / torch.from_numpy(e.size[groups[row]])).sum()/len(ids)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def quality(ranking, targets):
    discounts = 1/np.log2(np.arange(2,ranking.shape[1]+2))
    hits = (ranking[:,:,None] == targets[:,None,:]).any(2) & (ranking>0)
    sizes = (targets>0).sum(1)
    ideal = discounts.cumsum()[np.minimum(len(discounts),sizes)-1]
    return np.column_stack(((hits*discounts).sum(1)/ideal, hits.sum(1)/sizes))


@torch.no_grad()
def evaluate(net,e,t,h):
    if net is not None:
        net.eval()
    scores = []
    pop = torch.tensor(e.pop[1:],dtype=torch.float32)
    for ids in batches(np.arange(len(t))):
        groups = t[ids]
        history = h[ids]
        if net is None or not history.any():
            logits = pop.repeat(len(ids),1)
        else:
            logits = encode(net,e,history)
            logits[~history.any(1)] = pop
        # Use a common up-to-date exclusion list for every refresh schedule.
        start = e.offset[e.first[groups]]
        r, i = expand(start, e.offset[groups]-start)
        known = e.item[i]>0
        logits[r[known], e.item[i[known]]-1] = -torch.inf
        values, predicted = logits.topk(min(10,len(pop)),dim=1)
        ranking = np.where(values.isfinite().numpy(), predicted.numpy()+1, -1)
        truth = np.zeros((len(ids),e.size[groups].max()),dtype=int)
        r,i = expand(e.offset[groups],e.size[groups])
        truth[r,i-e.offset[groups[r]]] = e.item[i]
        scores.append(quality(ranking, truth))
    _,user,count = np.unique(e.user[t],return_inverse=True,return_counts=True)
    means = np.zeros((len(count),2))
    np.add.at(means,user,np.vstack(scores))
    return means/count[:,None]


def run(args):
    torch.set_num_threads(args.threads)
    e = Events(load(args.data))
    rng = np.random.default_rng(args.seed)
    def sample(split, limit):
        eligible = np.flatnonzero((e.split==split)&(e.known>0))
        if split==0:
            eligible = e.train
        if limit and limit<len(eligible):
            return np.sort(rng.choice(eligible,limit,replace=False))
        return eligible
    train = sample(0,args.train_limit)
    val = sample(1,args.eval_limit)
    test = sample(2,args.eval_limit)
    train_h = e.history(train,0,args.length)
    val_h = e.history(val,0,args.length)
    report = dict(config=vars(args), cuts=e.cuts.tolist(), catalog=len(e.catalog),
                  train=len(train), validation=len(val), test=len(test),
                  users=len(np.unique(e.user[test])),
                  catalog_coverage=float(e.known[e.split==2].sum()/e.size[e.split==2].sum()),
                  models={},results={})
    print(report,flush=True)
    models = {'popularity':None}
    for name in ['sasrec_lite','timerec']:
        torch.manual_seed(args.seed)
        net = NextBasket(len(e.pop),args.length,name=='timerec')
        optimizer = torch.optim.AdamW(net.parameters(),lr=.003)
        rng = np.random.default_rng(args.seed)
        best = -1
        for epoch in range(args.epochs):
            start = time.monotonic()
            loss = train_epoch(net,optimizer,e,train,train_h,rng)
            ndcg = evaluate(net,e,val,val_h)[:,0].mean()
            print(name,epoch+1,round(loss,4),round(ndcg,5),round(time.monotonic()-start,1),flush=True)
            if ndcg>best:
                best = ndcg
                models[name] = copy.deepcopy(net)
                report['models'][name] = dict(epoch=epoch+1,val_ndcg=best)
        if net.temporal:
            report['models'][name]['decay'] = F.softplus(models[name].raw_decay).tolist()
    for label,interval in SCHEDULES.items():
        start = time.process_time()
        history = e.history(test,interval,args.length)
        out = dict(history_cpu_seconds=time.process_time()-start,
                   fallback=float((~history.any(1)).mean()))
        results = report['results']
        results[label] = out
        paired = {}
        for name,net in models.items():
            if net is None and interval:
                out[name] = results['live'][name]
                continue
            paired[name] = evaluate(net,e,test,history)
            ndcg,recall = paired[name].mean(0)
            out[name] = dict(ndcg10=ndcg,recall10=recall)
        delta = paired['timerec'] - paired['sasrec_lite']
        resample = np.random.default_rng(args.seed).integers(len(delta),size=(1000,len(delta)))
        out['delta_ci95_ndcg_recall'] = np.quantile(delta[resample].mean(1),[.025,.975],axis=0).tolist()
        print(label,out,flush=True)
        Path(args.output).write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='~/Downloads/ml-1m.zip')
    p.add_argument('--output',default='results.json')
    for key,default in [('epochs',3),('length',50),('threads',2),('seed',42),
                        ('train-limit',0),('eval-limit',0)]:
        p.add_argument('--'+key,type=int,default=default)
    run(p.parse_args())
