# Choosing a bias

At each step a walk may have many valid next edges. `walk_bias` decides how it picks one.

| Bias | Prefers | Setup needed |
|---|---|---|
| `"Uniform"` | Nothing: all valid edges are equally likely | None |
| `"Linear"` | Edges closer in time, mildly | None |
| `"ExponentialIndex"` | Edges closer in time, strongly, by **rank** | None |
| `"ExponentialWeight"` | Edges closer in time, by actual **time gap** | `enable_weight_computation=True` |
| `"TemporalNode2Vec"` | As above, plus control over returning and exploring | `enable_temporal_node2vec=True` |

**Start with `"ExponentialIndex"`.** It favours nearby events, needs no setup, and does not
depend on the unit of your timestamps.

"Closer in time" depends on the direction. Forward walks prefer the **earliest** valid next
edge. Backward walks prefer the **latest** one.

## How strong is each bias?

Suppose a forward walk is at a node with four outgoing edges, at times 1, 2, 3 and 4. These
are the chances of taking each one:

| Bias | t = 1 | t = 2 | t = 3 | t = 4 |
|---|---|---|---|---|
| `"Uniform"` | 25% | 25% | 25% | 25% |
| `"Linear"` | 40% | 30% | 20% | 10% |
| `"ExponentialIndex"` | 64% | 24% | 9% | 3% |
| `"ExponentialWeight"` | 64% | 24% | 9% | 3% |

The last two match only because these timestamps are one unit apart. If they were 1000, 2000,
3000 and 4000, `"ExponentialIndex"` would not change, but `"ExponentialWeight"` would take the
first edge practically every time.

## ExponentialWeight and `timescale_bound`

`"ExponentialWeight"` weights an edge by `exp(-gap)`, where the gap is measured in your
timestamp unit. With Unix timestamps, even a one-minute gap makes an edge vanishingly
unlikely. Set `timescale_bound` to rescale time first, so that the graph's whole time span
maps to that value:

```python
from tempest import Tempest

graph = Tempest(
    is_directed=True,
    enable_weight_computation=True,
    timescale_bound=10.0,
)
graph.add_multiple_edges([0, 0, 0, 1], [1, 2, 3, 2], [1000, 2000, 3000, 4000])

walks = graph.get_random_walks_and_times_for_all_nodes(
    max_walk_len=10,
    walk_bias="ExponentialWeight",
    num_walks_per_node=5,
)
```

A larger value gives a stronger preference for nearby edges.

:::{warning}
If you forget `enable_weight_computation=True`, `"ExponentialWeight"` does **not** raise an
error. Every walk comes back empty. The same happens with `"TemporalNode2Vec"` without
`enable_temporal_node2vec=True`. If all your `lengths` are 0, check this first.
:::

## TemporalNode2Vec

This multiplies the `"ExponentialWeight"` preference by a factor based on where the walk just
came from:

| The next node is… | Factor |
|---|---|
| The previous node | `1 / p` |
| A neighbour of the previous node | `1` |
| Anything else | `1 / q` |

```python
graph = Tempest(
    is_directed=True,
    enable_temporal_node2vec=True,
    timescale_bound=10.0,
    temporal_node2vec_p=4.0,  # rarely step straight back
    temporal_node2vec_q=0.5,  # explore outwards
)
```

`p` and `q` must be greater than 0. With both left at 1, it behaves like
`"ExponentialWeight"`.

## The first edge

`initial_edge_bias` sets the bias for a walk's first edge only. It defaults to `walk_bias`. A
common choice is `"Uniform"`, so that walks start evenly across a node's history while later
steps still favour nearby events:

```python
graph = Tempest(is_directed=True)
graph.add_multiple_edges([0, 0, 1], [1, 2, 2], [10, 20, 30])

walks = graph.get_random_walks_and_times_for_all_nodes(
    max_walk_len=10,
    walk_bias="ExponentialIndex",
    num_walks_per_node=5,
    initial_edge_bias="Uniform",
)
```
