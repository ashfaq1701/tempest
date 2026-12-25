# Streaming edges

Call {py:meth}`~tempest.Tempest.add_multiple_edges` as often as you like. Each call adds a
batch, and the graph is ready to sample again when it returns.

## Sliding window

Set `max_time_capacity` to keep only recent edges. After each batch, Tempest removes edges
that are at least that much older than the newest timestamp it has seen:

```python
from tempest import Tempest

graph = Tempest(is_directed=True, max_time_capacity=10)

graph.add_multiple_edges([0, 1, 2, 3], [1, 2, 3, 4], [0, 5, 10, 15])
print(graph.get_edge_count())  # keeps t = 10 and 15

graph.add_multiple_edges([4], [5], [24])
print(graph.get_edge_count())  # keeps t = 15 and 24
```

```{code-block} text
:class: output

2
2
```

The window uses the same unit as your timestamps. The edge at `t = 5` was dropped because it
is exactly 10 older than 15.

Edges may arrive out of order. One that is already too old for the window is dropped.

## Walks for new activity

In an online setting you often only want walks for nodes that just changed:

```python
batches = [
    ([0, 1], [1, 2], [30, 31]),
    ([2, 3], [3, 0], [35, 36]),
]

for sources, targets, timestamps in batches:
    graph.add_multiple_edges(sources, targets, timestamps)
    nodes, times, lengths, _ = graph.get_random_walks_and_times_for_last_batch(
        max_walk_len=10,
        walk_bias="ExponentialIndex",
        num_walks_per_node=5,
        walk_direction="Backward_In_Time",
    )
    # update your model with these walks
```

In directed graphs these walks start from the batch's **source** nodes. In undirected graphs
they start from both ends.

## Tips

- Use larger batches where you can. Indexes are rebuilt after every batch, so adding edges one
  at a time is slow.
- Pass NumPy arrays (`int32` nodes, `int64` timestamps) rather than Python lists.
- Node ids must be non-negative. They are **not checked**, and a negative id can crash the
  Python process.
- Keep ids compact. Some storage grows with the largest id, not the number of nodes.
- {py:meth}`~tempest.Tempest.clear` empties the graph and
  {py:meth}`~tempest.Tempest.get_memory_used` reports its size in bytes.
