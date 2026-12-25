# Features

## Edge features

Pass one row per edge. Sampled walks then return the features of the edges they used:

```python
import numpy as np
from tempest import Tempest

graph = Tempest(is_directed=True, shuffle_walk_order=False)
graph.add_multiple_edges(
    sources=np.array([0, 1, 2], dtype=np.int32),
    targets=np.array([1, 2, 3], dtype=np.int32),
    timestamps=np.array([10, 20, 30], dtype=np.int64),
    edge_features=np.array([[0.1, 1.0], [0.2, 0.5], [0.9, 0.3]], dtype=np.float32),
)

nodes, _, lengths, edge_features = graph.get_random_walks_and_times_for_nodes(
    seed_nodes=[0],
    max_walk_len=5,
    walk_bias="Uniform",
    num_walks_per_node=1,
)
print(edge_features.shape)
print(edge_features[0])
```

```{code-block} text
:class: output

(1, 4, 2)
[[0.1 1. ]
 [0.2 0.5]
 [0.9 0.3]
 [0.  0. ]]
```

`edge_features[w, i]` belongs to the edge between `nodes[w, i]` and `nodes[w, i + 1]`. Unused
positions are filled with zeros, so use `lengths` to tell padding from real zeros.

Once a graph has edge features, every later batch must include them, with the same number of
columns. Otherwise `add_multiple_edges` raises a `RuntimeError`.

## Node features

Node features are stored next to the graph so you can look them up by node id. They do not
affect sampling.

```python
graph.set_node_features(
    node_ids=np.array([0, 2], dtype=np.int32),
    node_features=np.array([[1, 2], [3, 4]], dtype=np.float32),
)
print(graph.get_node_features())
```

```{code-block} text
:class: output

[[1. 2.]
 [0. 0.]
 [3. 4.]
 [0. 0.]]
```

Row `i` holds the features of node `i`. Nodes you have not set are zero.

:::{warning}
Add edges **before** node features. An id above the highest node id in the graph is not
checked and can crash the Python process.
:::
