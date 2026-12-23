# TimeRec

Does time-aware attention help when a recommender sees stale user histories? This CPU benchmark predicts which movies a user will rate next on [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/). Each timestamp is a set of movies rated together. Rating timestamps capture submission behavior and may differ from viewing order.

## Pilot results

With immediate updates, learned decay improved NDCG@10 by **8.1% relative** and Recall@10 by **10.1% relative** over the same attention model without decay. The absolute NDCG@10 difference was +0.00196, with a paired 95% user bootstrap interval of +0.00102 to +0.00288.

| History refresh | Baseline NDCG@10 | TimeRec NDCG@10 | Baseline Recall@10 | TimeRec Recall@10 |
| --- | ---: | ---: | ---: | ---: |
| Immediate | 0.02430 | 0.02625 | 0.04349 | 0.04789 |
| 15 minutes | 0.02098 | 0.02306 | 0.03875 | 0.04213 |
| 1 hour | 0.02006 | 0.02174 | 0.03718 | 0.03992 |
| 6 hours | 0.01968 | 0.02120 | 0.03638 | 0.03892 |
| 24 hours | 0.01981 | 0.02134 | 0.03658 | 0.03913 |

**Popularity is a strong control.** Ranking by training frequency scored 0.02507 NDCG@10 and 0.04307 Recall@10. It beat both neural models under every delayed schedule. TimeRec lost 18.7% of its immediate NDCG@10 with daily updates. The experiment provides no evidence that decay removes the need for fresh data.

This [pilot](pilot.json) uses one seed, 50,000 randomly selected training targets out of 353,870, and 20 history groups. Both models trained for three epochs. The best validation epoch was 3 for each. The intervals quantify user sampling uncertainty, excluding training seed variation. These results are specific to this split and task.

## Reproduce

Use Python 3.11 or later. The pilot used Python 3.13.9, NumPy 2.4.2 and PyTorch 2.8.0 on CPU. Download [ml-1m.zip](https://files.grouplens.org/datasets/movielens/ml-1m.zip) into ~/Downloads or pass --data with the archive path. Keep the zip intact.

~~~sh
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py --train-limit 50000 --length 20 --epochs 3 --output reproduction.json
~~~

For all training examples and 50 groups, run the following command. Change --seed to measure variation across runs.

~~~sh
python benchmark.py --epochs 5 --seed 42 --output full.json
~~~

## Method

1. [Data](data.py) splits 1,000,209 ratings at global 80th and 90th timestamp percentiles. All ties stay together. A query sees groups strictly before the latest refresh boundary, aligned to Unix time. Unknown movies are excluded. The 3,662 training movies cover 99.90% of test ratings.
2. [Model](model.py) uses a compact single-block [SASRec](https://arxiv.org/abs/1808.09781) variant with two heads and 32 dimensions. Average movie embeddings within a group, add positions, then compute only the last query over a causal prefix. TimeRec subtracts a learned nonnegative coefficient per head times log(1 + hours since each group relative to the last visible group). The baseline disables this penalty. No target timestamp enters attention.
3. [Training](benchmark.py) uses full-catalog cross-entropy with equal mass on each target movie. Both models share initial weights and batch order. Select by immediate validation NDCG@10 on 48,407 groups, then freeze weights for replay.
4. Score all training movies except previously rated titles. Use the same current exclusion list for every schedule to isolate stale model features. Fall back to popularity for empty histories. Evaluate 63,398 eligible groups from 1,208 users. Average within users, then across users. Use 1,000 paired user resamples. In the JSON, interval rows are lower and upper bounds and columns are NDCG and recall. CPU timings cover history construction only.

## Next experiments

Repeat with all training groups and multiple seeds. Compare GRU4Rec and BPR, then measure incremental feature update costs separately from offline replay. The current implementation uses NumPy and PyTorch.

## Data credit

F. Maxwell Harper and Joseph A. Konstan (2015). [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872). See the [GroupLens terms](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) before use. The dataset is excluded from this repository.
