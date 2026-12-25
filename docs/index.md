# Tempest

**Fast temporal random walks for graphs that change over time, on CPU or GPU.**

Tempest stores timestamped edges in memory and samples walks that respect time: every step
follows an edge that happened strictly after (or strictly before) the previous one. You can
keep adding edges as they arrive and sample from a sliding window.

```python
from tempest import Tempest

graph = Tempest(is_directed=True)
graph.add_multiple_edges(
    sources=[0, 1, 2],
    targets=[1, 2, 3],
    timestamps=[10, 20, 30],
)

nodes, timestamps, lengths, edge_features = graph.get_random_walks_and_times_for_all_nodes(
    max_walk_len=5,
    walk_bias="ExponentialIndex",
    num_walks_per_node=10,
)
```

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Getting started
:link: getting-started
:link-type: doc

Install Tempest, sample your first walks and read the output.
:::

:::{grid-item-card} User guide
:link: guide/index
:link-type: doc

Biases, walk direction, streaming, cutoffs, features, GPU and seeds.
:::

:::{grid-item-card} Examples
:link: examples/index
:link-type: doc

NetworkX, link prediction and node embeddings, end to end.
:::

:::{grid-item-card} API reference
:link: api/index
:link-type: doc

Every method, grouped by task.
:::
::::

```{toctree}
:hidden:

getting-started
guide/index
examples/index
api/index
```
