# TimeRec

How much ranking quality do we lose when user histories refresh once a day? Can a model that learns how quickly past interactions lose relevance narrow that gap?

**Status** — Experiment design. Training and evaluation are pending.

## Task and data

Predict the next set of movies a user will rate. [MovieLens 1M](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) contains 1,000,209 ratings from 6,040 users. Rating timestamps record when someone submitted a rating. They do not establish viewing order or enjoyment.

## Feature pipeline

Use Spark to group simultaneous ratings by user and timestamp. Split events chronologically into training, validation and test periods at the 80th and 90th timestamp percentiles. Keep ties together. For each target group, use only ratings strictly before the last refresh boundary. For immediate updates, use the target timestamp as the boundary.

Build sequences from the last 50 timestamp groups, pooling movie embeddings within each group. Compute elapsed time between groups. Check that adding a future event never changes an earlier example.

## Time-aware attention

Compare [SASRec](https://arxiv.org/abs/1808.09781) with a PyTorch variant that subtracts a penalty from each causal attention logit. The penalty is log(1 + elapsed hours) multiplied by a learned nonnegative coefficient per head. Setting every coefficient to zero should reproduce baseline logits with identical weights.

## Evaluation plan

| Dimension | Settings |
| --- | --- |
| Models | BPR matrix factorization, GRU4Rec, SASRec, TimeRec |
| History refresh | Immediate, 15 minutes, 1 hour, 6 hours, 24 hours |
| Ranking metrics | NDCG@10 and Recall@10 |
| Feature cost | CPU seconds per million input ratings on fixed hardware |

The 20 configurations share a training catalog and test targets. Train with immediate histories and freeze model weights for replay. Score all training-catalog movies excluding previously rated items using the same exclusion list across schedules. Use the same popularity fallback for empty histories. Report catalog coverage and the fallback rate separately.

Average metrics within each user before averaging across users. Compare TimeRec with SASRec at each refresh interval and report paired bootstrap confidence intervals over users. Report the change from immediate to daily updates for each model separately.
