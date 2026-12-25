# Link prediction

The task: given two nodes and a time, how likely are they to interact then? Good features come
from history, and every one must use only what happened **before** that time. Cutoffs take
care of that.

## Data

This makes a small synthetic history where each user keeps returning to a few favourite items:

```python
import numpy as np
from tempest import Tempest

rng = np.random.default_rng(0)
num_users, num_items, num_events = 200, 100, 20_000

favourites = rng.integers(num_users, num_users + num_items, size=(num_users, 5))
users = rng.integers(0, num_users, size=num_events)
items = favourites[users, rng.integers(0, 5, size=num_events)]
times = np.arange(num_events)

graph = Tempest(is_directed=False)
graph.add_multiple_edges(users, items, times)
```

## Examples to score

Take the last 2,000 events as positives, and pair each user with a random item as a negative:

```python
u = users[-2000:]
t = times[-2000:]
positive = items[-2000:]
negative = rng.integers(num_users, num_users + num_items, size=2000)
```

## Features

The whole history is in one graph, including the events being predicted. Passing `t` as the
cutoff keeps each row blind to its own event and everything after it:

```python
def features(u, v, t):
    pair_count = graph.get_pair_co_occurrence_counts(u, v, cutoff_times=t)
    popularity = graph.get_node_participation_counts(v, cutoff_times=t)
    _, last_seen = graph.get_latest_events_for_nodes(v, cutoff_times=t)
    recency = np.where(last_seen >= 0, t - last_seen, t.max())
    return np.column_stack([pair_count, popularity, recency])


x_pos = features(u, positive, t)
x_neg = features(u, negative, t)
```

## Score

Even the first feature alone, how often the pair met before, separates the two well. This
computes the AUC, the chance that a real event outranks a random one:

```python
def auc(pos, neg):
    diff = pos[:, None].astype(float) - neg[None, :]
    return (diff > 0).mean() + 0.5 * (diff == 0).mean()


score = auc(x_pos[:, 0], x_neg[:, 0])
print(score > 0.9)
```

```{code-block} text
:class: output

True
```

From here, feed the features to any classifier. For richer signals, sample walks for `u` and
`v` with the same cutoffs, as shown in [Cutoffs and queries](../guide/cutoffs.md).
