# Cutoffs and queries

When you train on temporal data, a model predicting an event at time `t` must not see anything
from `t` onwards. Cutoffs enforce this without building a separate graph for each time.

A cutoff is **exclusive**: only edges with a timestamp strictly less than it are used.

## Walks as of a given time

Pass one cutoff per seed node:

```python
from tempest import Tempest

graph = Tempest(is_directed=True, shuffle_walk_order=False)
graph.add_multiple_edges([0, 1, 2], [1, 2, 3], [10, 20, 30])

nodes, _, lengths, _ = graph.get_random_walks_and_times_for_nodes(
    seed_nodes=[3, 3],
    max_walk_len=4,
    walk_bias="ExponentialIndex",
    num_walks_per_node=1,
    walk_direction="Backward_In_Time",
    cutoff_times=[30, 31],
)
print(nodes)
```

```{code-block} text
:class: output

[[-1 -1 -1 -1]
 [ 0  1  2  3]]
```

As of time 30, node 3 has no history yet. As of time 31 it does.

## Fast history lookups

These answer common questions for many nodes at once, and take the same optional
`cutoff_times`:

| Question | Method |
|---|---|
| What was this node's last event, and with whom? | {py:meth}`~tempest.Tempest.get_latest_events_for_nodes` |
| How many events has this node had? | {py:meth}`~tempest.Tempest.get_node_participation_counts` |
| How often have these two nodes interacted? | {py:meth}`~tempest.Tempest.get_pair_co_occurrence_counts` |
| What is this node's degree right now? (no cutoff) | {py:meth}`~tempest.Tempest.get_node_degrees` |

```python
graph = Tempest(is_directed=True)
graph.add_multiple_edges([0, 0, 1], [1, 2, 2], [10, 20, 30])

partners, times = graph.get_latest_events_for_nodes([0, 0, 2], cutoff_times=[20, 21, 99])
print(partners, times)

print(graph.get_node_participation_counts([0, 0], cutoff_times=[10, 99]))
print(graph.get_pair_co_occurrence_counts([0, 1], [1, 0]))
```

```{code-block} text
:class: output

[ 1  2 -1] [10 20 -1]
[0 2]
[1 0]
```

In directed graphs these look at **outgoing** edges by default, which is why node 2 has no
latest event above. Pass `direction="Backward_In_Time"` for incoming edges. In undirected
graphs the direction makes no difference.
