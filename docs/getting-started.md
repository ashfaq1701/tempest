# Getting started

## Install

::::{tab-set}
:::{tab-item} Linux with an NVIDIA GPU
```sh
pip install tempest-rw
```

Wheels are published for x86-64 Linux (glibc 2.34 or newer) and Python 3.9, 3.10 and 3.11.
The CUDA runtime libraries are installed with it. You need an NVIDIA driver, but not the
CUDA toolkit.
:::

:::{tab-item} CPU only
Build from source, inside an activated virtual environment:

```sh
sudo apt install build-essential git libtbb-dev python3-dev
CMAKE_ARGS="-DHAS_CUDA=OFF" pip install git+https://github.com/ashfaq1701/tempest.git
```

This also works for Python versions that have no wheel. The packages above are for Ubuntu
and Debian; elsewhere you need a C++17 compiler with OpenMP, plus TBB.
:::

:::{tab-item} macOS
```sh
brew install llvm tbb
pip install git+https://github.com/ashfaq1701/tempest.git
```

macOS builds are CPU only.
:::
::::

The package is called `tempest-rw` on PyPI and `tempest` in Python.

## Sample your first walks

Create a graph, add edges, and ask for walks. Node ids are non-negative integers and
timestamps are integers in any unit you like.

```python
from tempest import Tempest

graph = Tempest(is_directed=True, shuffle_walk_order=False)
graph.add_multiple_edges(
    sources=[0, 1, 2],
    targets=[1, 2, 3],
    timestamps=[10, 20, 30],
)

nodes, timestamps, lengths, edge_features = graph.get_random_walks_and_times_for_all_nodes(
    max_walk_len=5,
    walk_bias="Uniform",
    num_walks_per_node=1,
)

print(nodes)
print(lengths)
```

```{code-block} text
:class: output

[[ 0  1  2  3 -1]
 [ 1  2  3 -1 -1]
 [ 2  3 -1 -1 -1]
 [-1 -1 -1 -1 -1]]
[4 3 2 0]
```

Each row is one walk. Node 3 has no outgoing edges, so its walk is empty and has length 0.

## Read the output

Every sampling method returns the same four values:

| Value | Shape | Contents |
|---|---|---|
| `nodes` | `[num_walks, max_walk_len]` | Visited nodes, padded with `-1` |
| `timestamps` | `[num_walks, max_walk_len]` | Time of the edge that led to each node |
| `lengths` | `[num_walks]` | How many entries in the row are valid |
| `edge_features` | `[num_walks, max_walk_len - 1, feature_dim]` | Features of each edge, or `None` |

Always use `lengths` to cut off the padding:

```python
for walk, times, length in zip(nodes, timestamps, lengths):
    print(walk[:length], times[1:length])
```

```{code-block} text
:class: output

[0 1 2 3] [10 20 30]
[1 2 3] [20 30]
[2 3] [30]
[] []
```

:::{important}
A walk of `n` nodes has only `n - 1` edges, so one timestamp in each row is a placeholder. In
forward walks it is the **first** entry, and holds the smallest 64-bit integer. In backward
walks it is the **last valid** entry, and holds the largest. Skip it before doing arithmetic
on timestamps.
:::

## Next steps

- [Choose a bias](guide/biases.md) to control which edges walks prefer.
- [Stream edges](guide/streaming.md) through a sliding window.
- [Train node embeddings](examples/embeddings.md) from the walks.
