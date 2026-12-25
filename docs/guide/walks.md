# Start nodes and direction

## Where walks start

| Method | Starts from |
|---|---|
| {py:meth}`~tempest.Tempest.get_random_walks_and_times_for_all_nodes` | Every node in the graph |
| {py:meth}`~tempest.Tempest.get_random_walks_and_times_for_nodes` | Nodes you list |
| {py:meth}`~tempest.Tempest.get_random_walks_and_times_for_last_batch` | Nodes in the most recent batch of edges |
| {py:meth}`~tempest.Tempest.get_random_walks_and_times` | Edges drawn from the whole graph |

The first three take `num_walks_per_node`. The last takes `num_walks_total`, and busy nodes
start more walks because they have more edges.

```python
from tempest import Tempest

graph = Tempest(is_directed=True, shuffle_walk_order=False)
graph.add_multiple_edges([0, 1, 2], [1, 2, 3], [10, 20, 30])

nodes, _, lengths, _ = graph.get_random_walks_and_times_for_nodes(
    seed_nodes=[0, 2],
    max_walk_len=4,
    walk_bias="Uniform",
    num_walks_per_node=2,
)
print(nodes)
```

```{code-block} text
:class: output

[[ 0  1  2  3]
 [ 0  1  2  3]
 [ 2  3 -1 -1]
 [ 2  3 -1 -1]]
```

:::{note}
Per-node methods shuffle the returned walks by default. Pass `shuffle_walk_order=False` to the
constructor if you rely on row order, for example to match walks back to `seed_nodes`.
:::

## Direction

`walk_direction` is `"Forward_In_Time"` by default. Use `"Backward_In_Time"` to ask what led
**up to** a node:

```python
nodes, timestamps, lengths, _ = graph.get_random_walks_and_times_for_nodes(
    seed_nodes=[3],
    max_walk_len=5,
    walk_bias="Uniform",
    num_walks_per_node=1,
    walk_direction="Backward_In_Time",
)
print(nodes[0, :lengths[0]])
print(timestamps[0, :lengths[0] - 1])
```

```{code-block} text
:class: output

[0 1 2 3]
[10 20 30]
```

Backward walks are returned in chronological order, so the start node is the **last** valid
entry in the row, not the first.

## When walks end early

A walk stops when it reaches `max_walk_len` nodes or has no valid next edge. Times must be
strictly increasing, so a walk never uses two edges with the same timestamp. If your
timestamps are coarse (whole days, say), walks will be short.

## Undirected graphs

With `is_directed=False`, walks can cross an edge either way, but time order still applies.
Each edge counts once in `get_edge_count()`.
