# NetworkX

Any NetworkX graph works if its nodes are non-negative integers and every edge has an integer
`timestamp`:

```python
import networkx as nx
from tempest import Tempest

g = nx.DiGraph()
g.add_edge(0, 1, timestamp=100)
g.add_edge(1, 2, timestamp=200)
g.add_edge(2, 3, timestamp=300)

graph = Tempest(is_directed=True)
graph.add_edges_from_networkx(g)
print(graph.get_node_count(), graph.get_edge_count())
```

```{code-block} text
:class: output

4 3
```

## Nodes with names

Convert labels to integers first, and keep the mapping to translate walks back:

```python
people = nx.DiGraph()
people.add_edge("ana", "bo", timestamp=1)
people.add_edge("bo", "cy", timestamp=2)

numbered = nx.convert_node_labels_to_integers(people, label_attribute="name")
names = nx.get_node_attributes(numbered, "name")

graph = Tempest(is_directed=True, shuffle_walk_order=False)
graph.add_edges_from_networkx(numbered)

nodes, _, lengths, _ = graph.get_random_walks_and_times_for_all_nodes(
    max_walk_len=3, walk_bias="Uniform", num_walks_per_node=1
)
for walk, length in zip(nodes, lengths):
    print([names[int(n)] for n in walk[:length]])
```

```{code-block} text
:class: output

['ana', 'bo', 'cy']
['bo', 'cy']
[]
```

## Back to NetworkX

```python
print(graph.to_networkx().edges(data=True))
```

```{code-block} text
:class: output

[(0, 1, {'timestamp': 1}), (1, 2, {'timestamp': 2})]
```

:::{note}
`to_networkx()` returns a `DiGraph` or `Graph`, which hold one edge per pair of nodes. If two
nodes interacted several times, only the latest timestamp survives. For large graphs, passing
arrays to `add_multiple_edges` is much faster than going through NetworkX.
:::
