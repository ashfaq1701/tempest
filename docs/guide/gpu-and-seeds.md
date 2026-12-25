# GPU and seeds

## Use a GPU

Set `use_gpu=True`. Everything else stays the same, and results still come back as NumPy
arrays:

```{code-block} python
:class: no-run

graph = Tempest(is_directed=True, use_gpu=True)
```

GPUs pay off when you sample many walks at once. For small graphs or a handful of walks, the
CPU is often just as good. Both use all available parallelism; on the CPU, set
`OMP_NUM_THREADS` to limit the number of threads.

To choose a device, pass `cuda_device_id`. Tempest restores the previous device after each
call, so it can share a process with PyTorch running on another GPU:

```{code-block} python
:class: no-run

graph = Tempest(is_directed=True, use_gpu=True, cuda_device_id=1)
```

If you run out of GPU memory, request fewer walks per call, lower `max_walk_len`, or set
`max_time_capacity` to keep fewer edges.

## Repeatable results

Pass `global_seed` to make a run repeatable:

```python
from tempest import Tempest


def sample_twice():
    graph = Tempest(is_directed=True, global_seed=42)
    graph.add_multiple_edges([0] * 50, list(range(1, 51)), list(range(50)))
    args = dict(max_walk_len=2, walk_bias="Uniform", num_walks_per_node=5)
    first = graph.get_random_walks_and_times_for_nodes([0], **args)[0]
    second = graph.get_random_walks_and_times_for_nodes([0], **args)[0]
    return first, second


a1, a2 = sample_twice()
b1, b2 = sample_twice()

print((a1 == b1).all() and (a2 == b2).all())  # a new graph replays the same walks
print((a1 == a2).all())  # but each call on one graph is different
```

```{code-block} text
:class: output

True
False
```

The seed fixes the whole **sequence** of calls, so you still get fresh walks every epoch. Make
the same calls in the same order to reproduce a run.
