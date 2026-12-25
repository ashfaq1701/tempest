# Node embeddings

Treat each walk as a sentence and each node as a word, then train Word2Vec. Because the walks
follow time, nodes end up close together when they are linked by plausible sequences of events.

This needs [gensim](https://radimrehurek.com/gensim/): `pip install gensim`.

## Sample walks

The synthetic graph below has two communities that rarely interact:

```python
import numpy as np
from tempest import Tempest

rng = np.random.default_rng(0)
num_events = 20_000

community = rng.integers(0, 2, size=num_events)
sources = rng.integers(0, 50, size=num_events) + 50 * community
crosses = rng.random(num_events) < 0.02
targets = rng.integers(0, 50, size=num_events) + 50 * (community ^ crosses)

graph = Tempest(is_directed=False, global_seed=1)
graph.add_multiple_edges(sources, targets, np.arange(num_events))

nodes, _, lengths, _ = graph.get_random_walks_and_times_for_all_nodes(
    max_walk_len=20,
    walk_bias="ExponentialIndex",
    num_walks_per_node=20,
    initial_edge_bias="Uniform",
)
```

`initial_edge_bias="Uniform"` spreads the starts over the whole history. Without it, most
walks would begin at each node's earliest events.

## Train

Drop the padding, skip walks with fewer than two nodes, and convert ids to strings:

```python
from gensim.models import Word2Vec

sentences = [
    [str(n) for n in walk[:length]]
    for walk, length in zip(nodes, lengths)
    if length >= 2
]

model = Word2Vec(
    sentences, vector_size=32, window=5, min_count=0, sg=1, epochs=5, workers=1, seed=1
)
```

## Check the result

Nodes should be more similar to their own community than to the other one:

```python
vectors = np.stack([model.wv[str(n)] for n in range(100)])
vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
similarity = vectors @ vectors.T

within = (similarity[:50, :50].mean() + similarity[50:, 50:].mean()) / 2
across = similarity[:50, 50:].mean()
print(within > across)
```

```{code-block} text
:class: output

True
```

## Adapting this

- **New data:** add a batch, call `get_random_walks_and_times_for_last_batch`, and continue
  training with `model.train(...)`. New nodes also need `model.build_vocab(..., update=True)`.
- **Evaluation:** sample walks with `cutoff_times`, or only add edges from the training period.
- **Tuning:** try `num_walks_per_node` and `max_walk_len` first, then the
  [bias](../guide/biases.md).
