import numpy as np
import pytest

from tempest import Tempest


def _chain(**options):
    graph = Tempest(is_directed=True, use_gpu=False, **options)
    graph.add_multiple_edges([0, 1, 2], [1, 2, 3], [10, 20, 30])
    return graph


def test_negative_node_id_raises_and_adds_nothing():
    graph = _chain()
    with pytest.raises(ValueError, match="non-negative"):
        graph.add_multiple_edges([4, -1], [5, 6], [40, 50])
    assert graph.get_edge_count() == 3


@pytest.mark.parametrize("node_id", [-1, 4])
def test_node_feature_id_outside_graph_raises(node_id):
    with pytest.raises(ValueError, match=str(node_id)):
        _chain().set_node_features(np.array([node_id]), np.ones((1, 2)))


@pytest.mark.parametrize(
    "bias, option",
    [
        ("ExponentialWeight", "enable_weight_computation"),
        ("TemporalNode2Vec", "enable_temporal_node2vec"),
    ],
)
def test_bias_needs_its_option(bias, option):
    with pytest.raises(ValueError, match=option):
        _chain().get_random_walks_and_times_for_all_nodes(4, bias, 1)

    lengths = _chain(**{option: True}).get_random_walks_and_times_for_all_nodes(4, bias, 1)[2]
    assert sorted(lengths) == [0, 2, 3, 4]


@pytest.mark.parametrize("name", ["temporal_node2vec_p", "temporal_node2vec_q"])
def test_node2vec_parameters_must_be_positive(name):
    with pytest.raises(ValueError, match=name):
        Tempest(is_directed=True, enable_temporal_node2vec=True, **{name: 0.0})
