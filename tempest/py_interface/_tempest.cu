#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <cstdlib>
#include <algorithm>
#include <optional>
#include "../src/proxies/Tempest.cuh"
#include "../src/proxies/RandomPicker.cuh"
#include <stdexcept>
#include "../src/data/enums.cuh"
#include "../src/common/const.cuh"
#include "../src/core/helpers.cuh"
#include "buffer_to_numpy.cuh"

namespace py = pybind11;

inline double resolve_temporal_node2vec_parameter(
    const std::optional<double>& temporal_param,
    const double default_value,
    const char* temporal_name) {

    const double value = temporal_param.value_or(default_value);

    if (value <= 0.0) {
        throw std::invalid_argument(
            std::string("'") + temporal_name + "' must be > 0.");
    }

    return value;
}

inline const RandomPickerType* get_picker_ptr_from_optional_string(
    const std::optional<std::string>& picker_str,
    std::optional<RandomPickerType>& picker_enum_storage) {

    if (picker_str.has_value()) {
        picker_enum_storage = picker_type_from_string(*picker_str);
        return &(*picker_enum_storage);
    }
    return nullptr;
}

PYBIND11_MODULE(_tempest, m)
{
    py::class_<Tempest>(m, "Tempest",
        R"(
        In-memory temporal graph with fast temporal random walk sampling.

        Add timestamped edges, then sample walks whose edges are strictly ordered in time.
        Edges can be added in batches, and max_time_capacity turns the graph into a
        sliding window over a stream.
        )")
        .def(py::init([](
                         const bool is_directed,
                         bool use_gpu,

                         const std::optional<int64_t> max_time_capacity,
                         const std::optional<bool> enable_weight_computation,
                         const std::optional<bool> enable_temporal_node2vec,
                         const std::optional<double> timescale_bound,

                         const std::optional<double> temporal_node2vec_p,
                         const std::optional<double> temporal_node2vec_q,

                         const std::optional<int> walk_padding_value,
                         const std::optional<uint64_t> global_seed,
                         const std::optional<bool> shuffle_walk_order,

                         const std::optional<int> cuda_device_id)
             {
                 return std::make_unique<Tempest>(
                     is_directed,
                     use_gpu,

                     max_time_capacity.value_or(-1),
                     enable_weight_computation.value_or(false),
                     enable_temporal_node2vec.value_or(false),
                     timescale_bound.value_or(DEFAULT_TIMESCALE_BOUND),

                     resolve_temporal_node2vec_parameter(
                         temporal_node2vec_p, DEFAULT_NODE2VEC_P, "temporal_node2vec_p"),
                     resolve_temporal_node2vec_parameter(
                         temporal_node2vec_q, DEFAULT_NODE2VEC_Q, "temporal_node2vec_q"),

                     walk_padding_value.value_or(EMPTY_NODE_VALUE),
                     global_seed.value_or(EMPTY_GLOBAL_SEED),
                     shuffle_walk_order.value_or(DEFAULT_SHUFFLE_WALK_ORDER),

                     cuda_device_id.value_or(0));
             }),
             R"(
             Initialize a temporal random walk generator.

             Args:
                 is_directed (bool): Whether edges are directed.
                 use_gpu (bool): Whether to store the graph and sample on the GPU. Defaults to False.
                 max_time_capacity (int, optional): Length of the sliding time window. After each
                     batch, edges with timestamp <= latest_time - max_time_capacity are removed.
                     Use -1 to keep all edges. Defaults to -1.
                 enable_weight_computation (bool, optional): Precompute the weights that the
                     "ExponentialWeight" bias needs. Defaults to False.
                 enable_temporal_node2vec (bool, optional): Prepare the graph for the
                     "TemporalNode2Vec" bias. Also enables weight computation. Defaults to False.
                 timescale_bound (float, optional): If positive, time differences are rescaled so
                     the full time span maps to this value before the exponential is applied.
                     If -1, raw time differences are used. Defaults to -1.
                 temporal_node2vec_p (float, optional): Return parameter p (> 0). Defaults to 1.0.
                 temporal_node2vec_q (float, optional): In-out parameter q (> 0). Defaults to 1.0.
                 walk_padding_value (int, optional): Node id used to fill the unused end of each
                     walk. Defaults to -1.
                 global_seed (int, optional): Seed for reproducible runs. Repeated calls on one
                     instance still draw different walks; a new instance with the same seed
                     replays the same sequence of calls. By default every call is randomly seeded.
                 shuffle_walk_order (bool, optional): Whether to shuffle the order of the returned
                     walks when sampling per node. Defaults to True.
                 cuda_device_id (int, optional): CUDA device this instance runs on. The device is
                     set on entry to every method and restored on exit, so other libraries can
                     use a different GPU. Ignored when use_gpu=False. Defaults to 0.
             )",
             py::arg("is_directed"),
             py::arg("use_gpu") = false,

             py::arg("max_time_capacity") = py::none(),
             py::arg("enable_weight_computation") = py::none(),
             py::arg("enable_temporal_node2vec") = py::none(),
             py::arg("timescale_bound") = py::none(),

             py::arg("temporal_node2vec_p") = py::none(),
             py::arg("temporal_node2vec_q") = py::none(),

             py::arg("walk_padding_value") = py::none(),
             py::arg("global_seed") = py::none(),
             py::arg("shuffle_walk_order") = py::none(),

             py::arg("cuda_device_id") = py::none())

        .def("add_multiple_edges", [](Tempest& tw,
                             const py::array_t<int>& sources,
                             const py::array_t<int>& targets,
                             const py::array_t<int64_t>& timestamps,
                             const py::object& edge_features_obj)
        {
            const auto sources_info = sources.request();
            const auto targets_info = targets.request();
            const auto timestamps_info = timestamps.request();

            if (sources_info.ndim != 1 || targets_info.ndim != 1 || timestamps_info.ndim != 1)
                throw std::runtime_error("Arrays must be 1-dimensional");

            const size_t num_edges = sources_info.shape[0];
            if (targets_info.shape[0] != num_edges || timestamps_info.shape[0] != num_edges)
                throw std::runtime_error("All arrays must have the same length");

            const auto sources_ptr = static_cast<int*>(sources_info.ptr);
            const auto targets_ptr = static_cast<int*>(targets_info.ptr);
            const auto* timestamps_ptr = static_cast<int64_t*>(timestamps_info.ptr);

            const float* edge_features_ptr = nullptr;
            size_t feature_dim = 0;
            std::optional<py::array_t<float, py::array::c_style | py::array::forcecast>> edge_features = std::nullopt;

            if (!edge_features_obj.is_none()) {
                edge_features = edge_features_obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
                const auto edge_features_info = edge_features->request();

                if (edge_features_info.ndim != 1 && edge_features_info.ndim != 2) {
                    throw std::runtime_error("edge_features must be a 1D or 2D NumPy array");
                }

                const auto num_edge_feature_values = static_cast<size_t>(edge_features_info.size);
                if (num_edges == 0 && num_edge_feature_values > 0) {
                    throw std::runtime_error("edge_features must be empty when there are no edges");
                }

                if (num_edges > 0 && num_edge_feature_values % num_edges != 0) {
                    throw std::runtime_error("edge_features size must be num_edges * feature_dim");
                }

                feature_dim = (num_edges == 0) ? 0 : num_edge_feature_values / num_edges;
                edge_features_ptr = static_cast<float*>(edge_features_info.ptr);
            }

            tw.add_multiple_edges(
                sources_ptr,
                targets_ptr,
                timestamps_ptr,
                num_edges,
                edge_features_ptr,
                feature_dim);
        },
        R"(
        Add multiple edges to the temporal graph.

        Args:
            sources (array_like): List or NumPy array of source node IDs (or first node in undirected graphs).
            targets (array_like): List or NumPy array of target node IDs (or second node in undirected graph).
            timestamps (array_like): List or NumPy array of timestamps representing when interactions occurred.
            edge_features (np.ndarray, optional): NumPy array of edge features/weights. The flattened size
                must equal num_edges * feature_dim. Can be either 1D (already flattened)
                or 2D with shape [num_edges, feature_dim].

        Raises:
            ValueError: If a node ID is negative.
            RuntimeError: If arrays have invalid dimensions, different edge lengths,
                or edge_features has an invalid total size.

        Note:
            NumPy arrays are faster than Python lists for large batches.
        )",
        py::arg("sources"),
        py::arg("targets"),
        py::arg("timestamps"),
        py::arg("edge_features") = py::none()
        )

        .def("set_node_features", [](Tempest& tw,
                              const py::array_t<int>& node_ids,
                              const py::array_t<float, py::array::c_style | py::array::forcecast>& node_features)
        {
            const auto node_ids_info = node_ids.request();
            const auto node_features_info = node_features.request();

            if (node_ids_info.ndim != 1) {
                throw std::runtime_error("node_ids must be a 1D NumPy array");
            }

            if (node_features_info.ndim != 2) {
                throw std::runtime_error("node_features must be a 2D NumPy array");
            }

            const auto num_nodes = static_cast<size_t>(node_ids_info.shape[0]);
            const auto feature_dim = static_cast<size_t>(node_features_info.shape[1]);

            if (static_cast<size_t>(node_features_info.shape[0]) != num_nodes) {
                throw std::runtime_error("node_features row count must match node_ids length");
            }

            if (feature_dim == 0 && num_nodes > 0) {
                throw std::runtime_error("node_features must have at least one column when node_ids is non-empty");
            }

            if (num_nodes == 0) {
                return;
            }

            tw.set_node_features(
                static_cast<const int*>(node_ids_info.ptr),
                num_nodes,
                static_cast<const float*>(node_features_info.ptr),
                feature_dim);
        },
        R"(
        Set dense feature vectors for specific node IDs.

        Args:
            node_ids (np.ndarray): 1D int32 array of node IDs. Each must be between 0 and the
                highest node ID already in the graph, so add edges first.
            node_features (np.ndarray): 2D float32 array with shape [num_nodes, feature_dim].

        Raises:
            ValueError: If a node ID is negative or above the highest ID in the graph.
            RuntimeError: If node_ids is not 1D, node_features is not 2D,
                or row count does not match number of node IDs.
        )",
        py::arg("node_ids"),
        py::arg("node_features")
        )

        .def("get_node_features", [](const Tempest& tw)
        {
            const int feature_dim_int = tw.node_feature_dim();
            const int max_node_id_int = tw.node_features_max_node_id();
            const std::vector<float> dense = tw.node_features_dense();

            if (feature_dim_int == 0 || max_node_id_int < 0 || dense.empty()) {
                return py::array_t<float>(
                    py::array::ShapeContainer{0, 0},
                    py::array::StridesContainer{0, 0});
            }

            const auto num_rows    = static_cast<ssize_t>(max_node_id_int + 1);
            const auto feature_dim = static_cast<ssize_t>(feature_dim_int);

            py::array_t<float> dense_node_features(
                py::array::ShapeContainer{num_rows, feature_dim},
                py::array::StridesContainer{
                    static_cast<ssize_t>(sizeof(float) * feature_dim),
                    static_cast<ssize_t>(sizeof(float))});

            const size_t total_values = static_cast<size_t>(num_rows) * static_cast<size_t>(feature_dim);
            std::copy_n(
                dense.data(),
                total_values,
                static_cast<float*>(dense_node_features.request().ptr));

            return dense_node_features;
        },
        R"(
        Return dense node features for all node IDs from 0 to max_node_id.

        Returns:
            np.ndarray: 2D float array with shape [max_node_id + 1, feature_dim],
                where row index corresponds to node ID.
        )")

        .def("get_random_walks_and_times_for_all_nodes", [](Tempest& tw,
                                               const int max_walk_len,
                                               const std::string& walk_bias,
                                               const int num_walks_per_node,
                                               const std::optional<std::string>& initial_edge_bias = std::nullopt,
                                               const std::string& walk_direction = "Forward_In_Time",
                                               const std::string& kernel_launch_type = "NODE_GROUPED")
            {
                const RandomPickerType walk_bias_enum = picker_type_from_string(walk_bias);
                std::optional<RandomPickerType> edge_bias_enum_opt;
                const RandomPickerType* initial_edge_bias_enum_ptr = get_picker_ptr_from_optional_string(
                    initial_edge_bias, edge_bias_enum_opt);
                const WalkDirection walk_direction_enum = walk_direction_from_string(walk_direction);
                const KernelLaunchType kernel_launch_type_enum =
                    kernel_launch_type_from_string(kernel_launch_type);

                auto walks = tw.get_random_walks_and_times_for_all_nodes(
                    max_walk_len,
                    &walk_bias_enum,
                    num_walks_per_node,
                    initial_edge_bias_enum_ptr,
                    walk_direction_enum,
                    kernel_launch_type_enum);

                const auto num_walks = static_cast<ssize_t>(walks.walk_set.num_walks());
                const auto walk_len = static_cast<ssize_t>(max_walk_len);

                auto rn = walks.walk_set.release_nodes();
                py::array_t<int> nodes_array(
                    py::array::ShapeContainer{num_walks, walk_len},
                    py::array::StridesContainer{static_cast<ssize_t>(sizeof(int) * max_walk_len), static_cast<ssize_t>(sizeof(int))},
                    static_cast<int*>(rn.ptr),
                    make_capsule(rn)
                );

                auto rt = walks.walk_set.release_timestamps();
                py::array_t<int64_t> timestamps_array(
                    py::array::ShapeContainer{num_walks, walk_len},
                    py::array::StridesContainer{static_cast<ssize_t>(sizeof(int64_t) * max_walk_len), static_cast<ssize_t>(sizeof(int64_t))},
                    static_cast<int64_t*>(rt.ptr),
                    make_capsule(rt)
                );

                auto rl = walks.walk_set.release_walk_lens();
                py::array_t<size_t> lens_array(
                    py::array::ShapeContainer{num_walks},
                    py::array::StridesContainer{static_cast<ssize_t>(sizeof(size_t))},
                    static_cast<size_t*>(rl.ptr),
                    make_capsule(rl)
                );

                py::object edge_features_array = py::none();
                if (walks.feature_dim > 0 && walks.walk_edge_features.size() > 0) {
                    const ssize_t edges_per_walk = static_cast<ssize_t>(std::max(0, max_walk_len - 1));
                    const auto feature_dim = static_cast<ssize_t>(walks.feature_dim);

                    auto re = walks.release_walk_edge_features();
                    edge_features_array = py::array_t<float>(
                        py::array::ShapeContainer{num_walks, edges_per_walk, feature_dim},
                        py::array::StridesContainer{
                            static_cast<ssize_t>(sizeof(float) * edges_per_walk * feature_dim),
                            static_cast<ssize_t>(sizeof(float) * feature_dim),
                            static_cast<ssize_t>(sizeof(float))},
                        static_cast<float*>(re.ptr),
                        make_capsule(re)
                    );
                }

                return std::make_tuple(nodes_array, timestamps_array, lens_array, edge_features_array);
            },
            R"(
            Generate temporal random walks with timestamps starting from all nodes.

            Args:
                max_walk_len (int): Maximum length of each random walk.
                walk_bias (str): How the next edge is chosen: "Uniform", "Linear",
                    "ExponentialIndex", "ExponentialWeight" or "TemporalNode2Vec".
                num_walks_per_node (int): Number of walks per starting node.
                initial_edge_bias (str, optional): Bias type for first edge selection.
                    Uses walk_bias if not specified.
                walk_direction (str, optional): Direction of temporal random walks.
                    Either "Forward_In_Time" (default) or "Backward_In_Time".
                kernel_launch_type (str, optional): GPU scheduling strategy. Keep the default,
                    "NODE_GROUPED", unless you are benchmarking. The alternatives are
                    "FULL_WALK" and "NODE_GROUPED_GLOBAL_ONLY".

            Returns:
                tuple: (nodes, timestamps, lengths, edge_features).

                - nodes: int32 array, shape [num_walks, max_walk_len].
                - timestamps: int64 array, shape [num_walks, max_walk_len].
                - lengths: uint64 array, shape [num_walks]; valid entries in each row.
                - edge_features: float32 array, shape [num_walks, max_walk_len - 1, feature_dim],
                  or None if the graph has no edge features.

            Raises:
                ValueError: If a bias is unknown, or needs an option that was not enabled
                    in the constructor.
            )",
            py::arg("max_walk_len"),
            py::arg("walk_bias"),
            py::arg("num_walks_per_node"),
            py::arg("initial_edge_bias") = py::none(),
            py::arg("walk_direction") = "Forward_In_Time",
            py::arg("kernel_launch_type") = "NODE_GROUPED")

        .def("get_random_walks_and_times_for_last_batch", [](Tempest& tw,
                                               const int max_walk_len,
                                               const std::string& walk_bias,
                                               const int num_walks_per_node,
                                               const std::optional<std::string>& initial_edge_bias = std::nullopt,
                                               const std::string& walk_direction = "Forward_In_Time",
                                               const std::string& kernel_launch_type = "NODE_GROUPED")
            {
                const RandomPickerType walk_bias_enum = picker_type_from_string(walk_bias);
                std::optional<RandomPickerType> edge_bias_enum_opt;
                const RandomPickerType* initial_edge_bias_enum_ptr = get_picker_ptr_from_optional_string(
                    initial_edge_bias, edge_bias_enum_opt);
                const WalkDirection walk_direction_enum = walk_direction_from_string(walk_direction);
                const KernelLaunchType kernel_launch_type_enum =
                    kernel_launch_type_from_string(kernel_launch_type);

                auto walks = tw.get_random_walks_and_times_for_last_batch(
                    max_walk_len,
                    &walk_bias_enum,
                    num_walks_per_node,
                    initial_edge_bias_enum_ptr,
                    walk_direction_enum,
                    kernel_launch_type_enum);

                const auto num_walks = static_cast<ssize_t>(walks.walk_set.num_walks());
                const auto walk_len = static_cast<ssize_t>(max_walk_len);

                auto rn = walks.walk_set.release_nodes();
                py::array_t<int> nodes_array(
                    py::array::ShapeContainer{num_walks, walk_len},
                    py::array::StridesContainer{static_cast<ssize_t>(sizeof(int) * max_walk_len), static_cast<ssize_t>(sizeof(int))},
                    static_cast<int*>(rn.ptr),
                    make_capsule(rn)
                );

                auto rt = walks.walk_set.release_timestamps();
                py::array_t<int64_t> timestamps_array(
                    py::array::ShapeContainer{num_walks, walk_len},
                    py::array::StridesContainer{static_cast<ssize_t>(sizeof(int64_t) * max_walk_len), static_cast<ssize_t>(sizeof(int64_t))},
                    static_cast<int64_t*>(rt.ptr),
                    make_capsule(rt)
                );

                auto rl = walks.walk_set.release_walk_lens();
                py::array_t<size_t> lens_array(
                    py::array::ShapeContainer{num_walks},
                    py::array::StridesContainer{static_cast<ssize_t>(sizeof(size_t))},
                    static_cast<size_t*>(rl.ptr),
                    make_capsule(rl)
                );

                py::object edge_features_array = py::none();
                if (walks.feature_dim > 0 && walks.walk_edge_features.size() > 0) {
                    const ssize_t edges_per_walk = static_cast<ssize_t>(std::max(0, max_walk_len - 1));
                    const auto feature_dim = static_cast<ssize_t>(walks.feature_dim);

                    auto re = walks.release_walk_edge_features();
                    edge_features_array = py::array_t<float>(
                        py::array::ShapeContainer{num_walks, edges_per_walk, feature_dim},
                        py::array::StridesContainer{
                            static_cast<ssize_t>(sizeof(float) * edges_per_walk * feature_dim),
                            static_cast<ssize_t>(sizeof(float) * feature_dim),
                            static_cast<ssize_t>(sizeof(float))},
                        static_cast<float*>(re.ptr),
                        make_capsule(re)
                    );
                }

                return std::make_tuple(nodes_array, timestamps_array, lens_array, edge_features_array);
            },
            R"(
            Generate temporal random walks starting from nodes in the last added edge batch.

            For directed graphs, walks start from unique source nodes of the last batch.
            For undirected graphs, walks start from the sorted union of unique source and
            target nodes of the last batch.

            Args:
                max_walk_len (int): Maximum length of each random walk.
                walk_bias (str): How the next edge is chosen: "Uniform", "Linear",
                    "ExponentialIndex", "ExponentialWeight" or "TemporalNode2Vec".
                num_walks_per_node (int): Number of walks per starting node.
                initial_edge_bias (str, optional): Bias type for first edge selection.
                    Uses walk_bias if not specified.
                walk_direction (str, optional): Direction of temporal random walks.
                    Either "Forward_In_Time" (default) or "Backward_In_Time".
                kernel_launch_type (str, optional): GPU scheduling strategy. Keep the default,
                    "NODE_GROUPED", unless you are benchmarking. The alternatives are
                    "FULL_WALK" and "NODE_GROUPED_GLOBAL_ONLY".

            Returns:
                tuple: (nodes, timestamps, lengths, edge_features).

                - nodes: int32 array, shape [num_walks, max_walk_len].
                - timestamps: int64 array, shape [num_walks, max_walk_len].
                - lengths: uint64 array, shape [num_walks]; valid entries in each row.
                - edge_features: float32 array, shape [num_walks, max_walk_len - 1, feature_dim],
                  or None if the graph has no edge features.

            Raises:
                ValueError: If a bias is unknown, or needs an option that was not enabled
                    in the constructor.
            )",
            py::arg("max_walk_len"),
            py::arg("walk_bias"),
            py::arg("num_walks_per_node"),
            py::arg("initial_edge_bias") = py::none(),
            py::arg("walk_direction") = "Forward_In_Time",
            py::arg("kernel_launch_type") = "NODE_GROUPED")

        .def("get_random_walks_and_times_for_nodes", [](Tempest& tw,
                                               const py::array_t<int, py::array::c_style | py::array::forcecast>& seed_nodes,
                                               const int max_walk_len,
                                               const std::string& walk_bias,
                                               const int num_walks_per_node,
                                               const std::optional<std::string>& initial_edge_bias = std::nullopt,
                                               const std::string& walk_direction = "Forward_In_Time",
                                               const std::string& kernel_launch_type = "NODE_GROUPED",
                                               const std::optional<py::array_t<int64_t, py::array::c_style | py::array::forcecast>>& cutoff_times = std::nullopt)
            {
                const RandomPickerType walk_bias_enum = picker_type_from_string(walk_bias);
                std::optional<RandomPickerType> edge_bias_enum_opt;
                const RandomPickerType* initial_edge_bias_enum_ptr = get_picker_ptr_from_optional_string(
                    initial_edge_bias, edge_bias_enum_opt);
                const WalkDirection walk_direction_enum = walk_direction_from_string(walk_direction);
                const KernelLaunchType kernel_launch_type_enum =
                    kernel_launch_type_from_string(kernel_launch_type);

                const py::buffer_info seed_info = seed_nodes.request();
                if (seed_info.ndim != 1) {
                    throw std::runtime_error("seed_nodes must be a 1D int32 array");
                }
                const int* seed_ptr = static_cast<const int*>(seed_info.ptr);
                const auto num_seed_nodes = static_cast<size_t>(seed_info.shape[0]);

                // Optional per-seed start-time cutoff. nullptr => unbounded.
                // Each cutoff is an EXCLUSIVE upper bound: the seed's walk may
                // only traverse edges strictly before it ("as of time t").
                const int64_t* cutoff_ptr = nullptr;
                py::buffer_info cutoff_info;
                if (cutoff_times.has_value()) {
                    cutoff_info = cutoff_times->request();
                    if (cutoff_info.ndim != 1) {
                        throw std::runtime_error("cutoff_times must be a 1D int64 array");
                    }
                    if (static_cast<size_t>(cutoff_info.shape[0]) != num_seed_nodes) {
                        throw std::runtime_error(
                            "cutoff_times must have the same length as seed_nodes");
                    }
                    cutoff_ptr = static_cast<const int64_t*>(cutoff_info.ptr);
                }

                auto walks = tw.get_random_walks_and_times_for_nodes(
                    seed_ptr,
                    num_seed_nodes,
                    cutoff_ptr,
                    max_walk_len,
                    &walk_bias_enum,
                    num_walks_per_node,
                    initial_edge_bias_enum_ptr,
                    walk_direction_enum,
                    kernel_launch_type_enum);

                const auto num_walks = static_cast<ssize_t>(walks.walk_set.num_walks());
                const auto walk_len = static_cast<ssize_t>(max_walk_len);

                auto rn = walks.walk_set.release_nodes();
                py::array_t<int> nodes_array(
                    py::array::ShapeContainer{num_walks, walk_len},
                    py::array::StridesContainer{static_cast<ssize_t>(sizeof(int) * max_walk_len), static_cast<ssize_t>(sizeof(int))},
                    static_cast<int*>(rn.ptr),
                    make_capsule(rn)
                );

                auto rt = walks.walk_set.release_timestamps();
                py::array_t<int64_t> timestamps_array(
                    py::array::ShapeContainer{num_walks, walk_len},
                    py::array::StridesContainer{static_cast<ssize_t>(sizeof(int64_t) * max_walk_len), static_cast<ssize_t>(sizeof(int64_t))},
                    static_cast<int64_t*>(rt.ptr),
                    make_capsule(rt)
                );

                auto rl = walks.walk_set.release_walk_lens();
                py::array_t<size_t> lens_array(
                    py::array::ShapeContainer{num_walks},
                    py::array::StridesContainer{static_cast<ssize_t>(sizeof(size_t))},
                    static_cast<size_t*>(rl.ptr),
                    make_capsule(rl)
                );

                py::object edge_features_array = py::none();
                if (walks.feature_dim > 0 && walks.walk_edge_features.size() > 0) {
                    const ssize_t edges_per_walk = static_cast<ssize_t>(std::max(0, max_walk_len - 1));
                    const auto feature_dim = static_cast<ssize_t>(walks.feature_dim);

                    auto re = walks.release_walk_edge_features();
                    edge_features_array = py::array_t<float>(
                        py::array::ShapeContainer{num_walks, edges_per_walk, feature_dim},
                        py::array::StridesContainer{
                            static_cast<ssize_t>(sizeof(float) * edges_per_walk * feature_dim),
                            static_cast<ssize_t>(sizeof(float) * feature_dim),
                            static_cast<ssize_t>(sizeof(float))},
                        static_cast<float*>(re.ptr),
                        make_capsule(re)
                    );
                }

                return std::make_tuple(nodes_array, timestamps_array, lens_array, edge_features_array);
            },
            R"(
            Generate temporal random walks starting from the given seed nodes.

            Walks are emitted in the order seed_nodes[0] x num_walks_per_node,
            seed_nodes[1] x num_walks_per_node, ... (unless shuffle_walk_order=True at
            construction, which shuffles the flat order).

            Args:
                seed_nodes (np.ndarray): 1D int32 array of node ids to start walks from.
                max_walk_len (int): Maximum length of each random walk.
                walk_bias (str): How the next edge is chosen: "Uniform", "Linear",
                    "ExponentialIndex", "ExponentialWeight" or "TemporalNode2Vec".
                num_walks_per_node (int): Number of walks per seed node.
                initial_edge_bias (str, optional): Bias type for first edge selection.
                    Uses walk_bias if not specified.
                walk_direction (str, optional): Direction of temporal random walks.
                    Either "Forward_In_Time" (default) or "Backward_In_Time".
                kernel_launch_type (str, optional): GPU scheduling strategy. Keep the default,
                    "NODE_GROUPED", unless you are benchmarking. The alternatives are
                    "FULL_WALK" and "NODE_GROUPED_GLOBAL_ONLY".
                cutoff_times (np.ndarray, optional): 1D int64 array, same length as
                    seed_nodes. Each entry is an EXCLUSIVE per-seed time horizon —
                    that seed's walks may only traverse edges with timestamp strictly
                    less than it ("walk this node as of time t"). For backward walks
                    this bounds the start edge (later hops are already earlier); for
                    forward walks it caps every hop. Omit (or None) for unbounded walks.

            Returns:
                tuple: (nodes, timestamps, lengths, edge_features).

                - nodes: int32 array, shape [num_walks, max_walk_len].
                - timestamps: int64 array, shape [num_walks, max_walk_len].
                - lengths: uint64 array, shape [num_walks]; valid entries in each row.
                - edge_features: float32 array, shape [num_walks, max_walk_len - 1, feature_dim],
                  or None if the graph has no edge features.

            Raises:
                ValueError: If a bias is unknown, or needs an option that was not enabled
                    in the constructor.
            )",
            py::arg("seed_nodes"),
            py::arg("max_walk_len"),
            py::arg("walk_bias"),
            py::arg("num_walks_per_node"),
            py::arg("initial_edge_bias") = py::none(),
            py::arg("walk_direction") = "Forward_In_Time",
            py::arg("kernel_launch_type") = "NODE_GROUPED",
            py::arg("cutoff_times") = py::none())

        .def("get_random_walks_and_times", [](Tempest& tw,
                                               const int max_walk_len,
                                               const std::string& walk_bias,
                                               const int num_walks_total,
                                               const std::optional<std::string>& initial_edge_bias = std::nullopt,
                                               const std::string& walk_direction = "Forward_In_Time",
                                               const std::string& kernel_launch_type = "NODE_GROUPED")
            {
                const RandomPickerType walk_bias_enum = picker_type_from_string(walk_bias);
                std::optional<RandomPickerType> edge_bias_enum_opt;
                const RandomPickerType* initial_edge_bias_enum_ptr = get_picker_ptr_from_optional_string(
                    initial_edge_bias, edge_bias_enum_opt);

                const WalkDirection walk_direction_enum = walk_direction_from_string(walk_direction);
                const KernelLaunchType kernel_launch_type_enum =
                    kernel_launch_type_from_string(kernel_launch_type);

                auto walks = tw.get_random_walks_and_times(
                    max_walk_len,
                    &walk_bias_enum,
                    num_walks_total,
                    initial_edge_bias_enum_ptr,
                    walk_direction_enum,
                    kernel_launch_type_enum);

                const auto num_walks = static_cast<ssize_t>(walks.walk_set.num_walks());
                const auto walk_len = static_cast<ssize_t>(max_walk_len);

                auto rn = walks.walk_set.release_nodes();
                py::array_t<int> nodes_array(
                    py::array::ShapeContainer{num_walks, walk_len},
                    py::array::StridesContainer{static_cast<ssize_t>(sizeof(int) * max_walk_len), static_cast<ssize_t>(sizeof(int))},
                    static_cast<int*>(rn.ptr),
                    make_capsule(rn)
                );

                auto rt = walks.walk_set.release_timestamps();
                py::array_t<int64_t> timestamps_array(
                    py::array::ShapeContainer{num_walks, walk_len},
                    py::array::StridesContainer{static_cast<ssize_t>(sizeof(int64_t) * max_walk_len), static_cast<ssize_t>(sizeof(int64_t))},
                    static_cast<int64_t*>(rt.ptr),
                    make_capsule(rt)
                );

                auto rl = walks.walk_set.release_walk_lens();
                py::array_t<size_t> lens_array(
                    py::array::ShapeContainer{num_walks},
                    py::array::StridesContainer{static_cast<ssize_t>(sizeof(size_t))},
                    static_cast<size_t*>(rl.ptr),
                    make_capsule(rl)
                );

                py::object edge_features_array = py::none();
                if (walks.feature_dim > 0 && walks.walk_edge_features.size() > 0) {
                    const ssize_t edges_per_walk = static_cast<ssize_t>(std::max(0, max_walk_len - 1));
                    const auto feature_dim = static_cast<ssize_t>(walks.feature_dim);

                    auto re = walks.release_walk_edge_features();
                    edge_features_array = py::array_t<float>(
                        py::array::ShapeContainer{num_walks, edges_per_walk, feature_dim},
                        py::array::StridesContainer{
                            static_cast<ssize_t>(sizeof(float) * edges_per_walk * feature_dim),
                            static_cast<ssize_t>(sizeof(float) * feature_dim),
                            static_cast<ssize_t>(sizeof(float))},
                        static_cast<float*>(re.ptr),
                        make_capsule(re)
                    );
                }

                return std::make_tuple(nodes_array, timestamps_array, lens_array, edge_features_array);
            },
            R"(
            Generate a fixed total number of temporal random walks.

            Each walk starts from an edge drawn from the whole graph using initial_edge_bias.

            Args:
                max_walk_len (int): Maximum length of each random walk.
                walk_bias (str): How the next edge is chosen: "Uniform", "Linear",
                    "ExponentialIndex", "ExponentialWeight" or "TemporalNode2Vec".
                num_walks_total (int): Total Number of walks to generate.
                initial_edge_bias (str, optional): Bias type for first edge selection.
                    Uses walk_bias if not specified.
                walk_direction (str, optional): Direction of temporal random walks.
                    Either "Forward_In_Time" (default) or "Backward_In_Time".
                kernel_launch_type (str, optional): GPU scheduling strategy. Keep the default,
                    "NODE_GROUPED", unless you are benchmarking. The alternatives are
                    "FULL_WALK" and "NODE_GROUPED_GLOBAL_ONLY".

            Returns:
                tuple: (nodes, timestamps, lengths, edge_features).

                - nodes: int32 array, shape [num_walks, max_walk_len].
                - timestamps: int64 array, shape [num_walks, max_walk_len].
                - lengths: uint64 array, shape [num_walks]; valid entries in each row.
                - edge_features: float32 array, shape [num_walks, max_walk_len - 1, feature_dim],
                  or None if the graph has no edge features.

            Raises:
                ValueError: If a bias is unknown, or needs an option that was not enabled
                    in the constructor.
            )",
            py::arg("max_walk_len"),
            py::arg("walk_bias"),
            py::arg("num_walks_total"),
            py::arg("initial_edge_bias") = py::none(),
            py::arg("walk_direction") = "Forward_In_Time",
            py::arg("kernel_launch_type") = "NODE_GROUPED")

        .def("get_node_count", &Tempest::get_node_count,
            R"(
            Get total number of nodes in the graph.

            Returns:
                int: Number of active nodes.
            )")

        .def("get_edge_count", &Tempest::get_edge_count,
             R"(
             Return the number of edges currently in the graph.

             Returns:
                int: Number of edges. An undirected edge counts once.
             )")

        .def("get_node_ids", [](const Tempest& tw)
             {
                 const auto& node_ids = tw.get_node_ids();
                 py::array_t<int> py_node_ids(static_cast<long>(node_ids.size()));

                 auto py_node_ids_mutable = py_node_ids.mutable_unchecked<1>();
                 for (size_t i = 0; i < node_ids.size(); ++i)
                 {
                     py_node_ids_mutable(i) = node_ids[i];
                 }

                 return py_node_ids;
             },
             R"(
             Return the IDs of all nodes in the temporal graph.

             Returns:
                np.ndarray: A NumPy array with all node IDs.
            )"
        )

        .def("get_node_degrees", [](const Tempest& tw,
                              const py::array_t<int, py::array::c_style | py::array::forcecast>& nodes,
                              const std::string& direction)
             {
                 const py::buffer_info nodes_info = nodes.request();
                 if (nodes_info.ndim != 1) {
                     throw std::runtime_error("nodes must be a 1D int32 array");
                 }
                 const WalkDirection direction_enum = walk_direction_from_string(direction);

                 const auto* nodes_ptr = static_cast<const int*>(nodes_info.ptr);
                 const auto num_nodes = static_cast<size_t>(nodes_info.shape[0]);

                 const std::vector<int64_t> degrees = tw.get_node_degrees(
                     nodes_ptr, num_nodes, direction_enum);

                 py::array_t<int64_t> result(static_cast<ssize_t>(degrees.size()));
                 if (!degrees.empty()) {
                     std::copy_n(
                         degrees.data(), degrees.size(),
                         static_cast<int64_t*>(result.request().ptr));
                 }
                 return result;
             },
             R"(
             Return the degree of each queried node, in the same order as the input.

             Each node's degree is read in O(1) from the CSR node-edge index, and
             all nodes are processed in parallel (thrust on GPU, OpenMP on CPU).
             The input may contain duplicates; out-of-range or inactive node ids
             yield a degree of 0.

             Args:
                 nodes (np.ndarray): 1D int32 array of node ids (duplicates allowed).
                 direction (str, optional): "Forward_In_Time" (default) returns
                     out-degree, "Backward_In_Time" returns in-degree. For
                     undirected graphs both return the total degree.

             Returns:
                 np.ndarray: 1D int64 array of degrees, len == len(nodes).
             )",
             py::arg("nodes"),
             py::arg("direction") = "Forward_In_Time")

        .def("get_latest_events_for_nodes", [](const Tempest& tw,
                              const py::array_t<int, py::array::c_style | py::array::forcecast>& nodes,
                              const std::optional<py::array_t<int64_t, py::array::c_style | py::array::forcecast>>& cutoff_times,
                              const std::string& direction)
             {
                 const py::buffer_info nodes_info = nodes.request();
                 if (nodes_info.ndim != 1) {
                     throw std::runtime_error("nodes must be a 1D int32 array");
                 }
                 const auto* nodes_ptr = static_cast<const int*>(nodes_info.ptr);
                 const auto num_nodes = static_cast<size_t>(nodes_info.shape[0]);

                 // Optional per-node EXCLUSIVE cutoff; nullptr => whole history.
                 const int64_t* cutoff_ptr = nullptr;
                 py::buffer_info cutoff_info;
                 if (cutoff_times.has_value()) {
                     cutoff_info = cutoff_times->request();
                     if (cutoff_info.ndim != 1) {
                         throw std::runtime_error("cutoff_times must be a 1D int64 array");
                     }
                     if (static_cast<size_t>(cutoff_info.shape[0]) != num_nodes) {
                         throw std::runtime_error("cutoff_times must have the same length as nodes");
                     }
                     cutoff_ptr = static_cast<const int64_t*>(cutoff_info.ptr);
                 }

                 const WalkDirection direction_enum = walk_direction_from_string(direction);
                 // {partner_nodes, timestamps}, each length num_nodes.
                 const auto out = tw.get_latest_events_for_nodes(
                     nodes_ptr, num_nodes, cutoff_ptr, direction_enum);
                 const std::vector<int64_t>& partner_nodes = out.first;
                 const std::vector<int64_t>& timestamps = out.second;

                 py::array_t<int64_t> nodes_arr(static_cast<ssize_t>(partner_nodes.size()));
                 py::array_t<int64_t> ts_arr(static_cast<ssize_t>(timestamps.size()));
                 if (!partner_nodes.empty()) {
                     std::copy_n(partner_nodes.data(), partner_nodes.size(),
                                 static_cast<int64_t*>(nodes_arr.request().ptr));
                     std::copy_n(timestamps.data(), timestamps.size(),
                                 static_cast<int64_t*>(ts_arr.request().ptr));
                 }
                 return py::make_tuple(nodes_arr, ts_arr);
             },
             R"(
             Latest EVENT for each queried node, strictly before its cutoff.

             For each node, returns its most recent edge with t_edge < cutoff (the
             node's latest edge overall when cutoff_times is None) as BOTH endpoints:
             the PARTNER node (the other endpoint of that edge) and the timestamp.
             Both are -1 when the node has no such edge (inactive, isolated, or all
             its edges are at/after the cutoff). O(log G) per node via the sorted
             timestamp-group CSR; parallel (thrust on GPU, OpenMP on CPU).

             Args:
                 nodes (np.ndarray): 1D int32 array of node ids (duplicates allowed).
                 cutoff_times (np.ndarray, optional): 1D int64 array, one EXCLUSIVE
                     cutoff per node (same length as nodes). None => whole history.
                 direction (str, optional): "Forward_In_Time" (default) uses the
                     node's outbound edges, "Backward_In_Time" its inbound edges;
                     undirected graphs use all incident edges either way.

             Returns:
                 tuple: (partner_nodes, timestamps), each a
                     1D int64 array of len == len(nodes); -1 where none. Unpack as
                     ``partners, timestamps = get_latest_events_for_nodes(...)``.
             )",
             py::arg("nodes"),
             py::arg("cutoff_times") = py::none(),
             py::arg("direction") = "Forward_In_Time")

        .def("get_node_participation_counts", [](const Tempest& tw,
                              const py::array_t<int, py::array::c_style | py::array::forcecast>& nodes,
                              const std::optional<py::array_t<int64_t, py::array::c_style | py::array::forcecast>>& cutoff_times,
                              const std::string& direction)
             {
                 const py::buffer_info nodes_info = nodes.request();
                 if (nodes_info.ndim != 1) {
                     throw std::runtime_error("nodes must be a 1D int32 array");
                 }
                 const auto* nodes_ptr = static_cast<const int*>(nodes_info.ptr);
                 const auto num_nodes = static_cast<size_t>(nodes_info.shape[0]);

                 const int64_t* cutoff_ptr = nullptr;
                 py::buffer_info cutoff_info;
                 if (cutoff_times.has_value()) {
                     cutoff_info = cutoff_times->request();
                     if (cutoff_info.ndim != 1) {
                         throw std::runtime_error("cutoff_times must be a 1D int64 array");
                     }
                     if (static_cast<size_t>(cutoff_info.shape[0]) != num_nodes) {
                         throw std::runtime_error("cutoff_times must have the same length as nodes");
                     }
                     cutoff_ptr = static_cast<const int64_t*>(cutoff_info.ptr);
                 }

                 const WalkDirection direction_enum = walk_direction_from_string(direction);
                 const std::vector<int64_t> out = tw.get_node_participation_counts(
                     nodes_ptr, num_nodes, cutoff_ptr, direction_enum);

                 py::array_t<int64_t> result(static_cast<ssize_t>(out.size()));
                 if (!out.empty()) {
                     std::copy_n(out.data(), out.size(),
                                 static_cast<int64_t*>(result.request().ptr));
                 }
                 return result;
             },
             R"(
             Number of edges each queried node participates in, strictly before its cutoff.

             For each node, counts its edges with t_edge < cutoff (the node's total
             degree when cutoff_times is None). 0 when the node has no such edge.
             O(log G) per node via the sorted timestamp-group CSR; parallel (thrust
             on GPU, OpenMP on CPU).

             Args:
                 nodes (np.ndarray): 1D int32 array of node ids (duplicates allowed).
                 cutoff_times (np.ndarray, optional): 1D int64 array, one EXCLUSIVE
                     cutoff per node (same length as nodes). None => whole history.
                 direction (str, optional): "Forward_In_Time" (default) counts the
                     node's outbound edges, "Backward_In_Time" its inbound edges;
                     undirected graphs count all incident edges either way.

             Returns:
                 np.ndarray: 1D int64 array of counts, len == len(nodes).
             )",
             py::arg("nodes"),
             py::arg("cutoff_times") = py::none(),
             py::arg("direction") = "Forward_In_Time")

        .def("get_pair_co_occurrence_counts", [](const Tempest& tw,
                              const py::array_t<int, py::array::c_style | py::array::forcecast>& us,
                              const py::array_t<int, py::array::c_style | py::array::forcecast>& vs,
                              const std::optional<py::array_t<int64_t, py::array::c_style | py::array::forcecast>>& cutoff_times,
                              const std::string& direction)
             {
                 const py::buffer_info us_info = us.request();
                 const py::buffer_info vs_info = vs.request();
                 if (us_info.ndim != 1 || vs_info.ndim != 1) {
                     throw std::runtime_error("us and vs must be 1D int32 arrays");
                 }
                 if (us_info.shape[0] != vs_info.shape[0]) {
                     throw std::runtime_error("us and vs must have the same length");
                 }
                 const auto* us_ptr = static_cast<const int*>(us_info.ptr);
                 const auto* vs_ptr = static_cast<const int*>(vs_info.ptr);
                 const auto num_pairs = static_cast<size_t>(us_info.shape[0]);

                 const int64_t* cutoff_ptr = nullptr;
                 py::buffer_info cutoff_info;
                 if (cutoff_times.has_value()) {
                     cutoff_info = cutoff_times->request();
                     if (cutoff_info.ndim != 1) {
                         throw std::runtime_error("cutoff_times must be a 1D int64 array");
                     }
                     if (static_cast<size_t>(cutoff_info.shape[0]) != num_pairs) {
                         throw std::runtime_error("cutoff_times must have the same length as us");
                     }
                     cutoff_ptr = static_cast<const int64_t*>(cutoff_info.ptr);
                 }

                 const WalkDirection direction_enum = walk_direction_from_string(direction);
                 const std::vector<int64_t> out = tw.get_pair_co_occurrence_counts(
                     us_ptr, vs_ptr, num_pairs, cutoff_ptr, direction_enum);

                 py::array_t<int64_t> result(static_cast<ssize_t>(out.size()));
                 if (!out.empty()) {
                     std::copy_n(out.data(), out.size(),
                                 static_cast<int64_t*>(result.request().ptr));
                 }
                 return result;
             },
             R"(
             Number of edges between each queried pair (u, v), strictly before its cutoff.

             For each pair, counts the edges u->v with t_edge < cutoff (all history when
             cutoff_times is None). 0 when there is no such edge. O(log G_u + log G_v +
             min(D_u, D_v)) per pair: the cutoff is a binary search over the sorted
             timestamp-group CSR, then the endpoint with fewer edges before the cutoff
             is scanned; parallel (thrust on GPU, OpenMP on CPU).

             Args:
                 us (np.ndarray): 1D int32 array of first endpoints.
                 vs (np.ndarray): 1D int32 array of second endpoints (same length as us).
                 cutoff_times (np.ndarray, optional): 1D int64 array, one EXCLUSIVE
                     cutoff per pair (same length as us). None => whole history.
                 direction (str, optional): "Forward_In_Time" (default) counts edges
                     u->v, "Backward_In_Time" edges v->u; undirected graphs count edges
                     between u and v either way.

             Returns:
                 np.ndarray: 1D int64 array of counts, len == len(us).
             )",
             py::arg("us"),
             py::arg("vs"),
             py::arg("cutoff_times") = py::none(),
             py::arg("direction") = "Forward_In_Time")

        .def("clear", &Tempest::clear,
             R"(
            Remove all edges and node features from the graph.
            )"
        )

        .def("get_memory_used", &Tempest::get_memory_used,
            R"(
            Returns the memory used by the application in bytes.

            Returns:
                int: The total number of bytes allocated.
            )"
        )

        .def("add_edges_from_networkx", [](Tempest& tw, const py::object& nx_graph)
             {
                 const py::object edges = nx_graph.attr("edges")(py::arg("data") = true);

                 std::vector<std::tuple<int, int, int64_t>> edge_infos;
                 for (const auto& edge : edges)
                 {
                     auto edge_tuple = edge.cast<py::tuple>();
                     const int source = py::cast<int>(edge_tuple[0]);
                     const int target = py::cast<int>(edge_tuple[1]);
                     const auto attrs = edge_tuple[2].cast<py::dict>();
                     const int64_t timestamp = py::cast<int64_t>(attrs["timestamp"]);

                     edge_infos.emplace_back(source, target, timestamp);
                 }

                 tw.add_multiple_edges(edge_infos);
             },
             R"(
            Add edges from a NetworkX graph.

            Args:
                nx_graph (networkx.Graph): Graph with integer node ids, where every edge has an
                    integer "timestamp" attribute.
            )",
            py::arg("nx_graph")
        )

        .def("to_networkx", [](Tempest& tw)
             {
                 const auto edges = tw.get_edges();

                 const py::module nx = py::module::import("networkx");
                 const py::object GraphClass = tw.get_is_directed() ? nx.attr("DiGraph") : nx.attr("Graph");
                 py::object nx_graph = GraphClass();

                 for (const auto& [src, dest, ts] : edges)
                 {
                     py::dict kwargs;
                     kwargs["timestamp"] = ts;

                     nx_graph.attr("add_edge")(src, dest, **kwargs);
                 }

                 return nx_graph;
             },
             R"(
             Export graph to NetworkX format.

             Repeated edges between the same two nodes collapse into one, keeping the
             latest timestamp.

             Returns:
                networkx.Graph: DiGraph or Graph with timestamp edge attributes.
            )"
        );

    py::class_<LinearRandomPicker>(m, "LinearRandomPicker",
        "Picks an index with linearly increasing (or decreasing) probability.")
        .def(py::init([](const bool use_gpu)
             {
                 return LinearRandomPicker(use_gpu);
             }),
             R"(
            Initialize linear time decay random picker.

            Args:
                use_gpu (bool): Should use GPU or not.
            )",
             py::arg("use_gpu") = false)

        .def("pick_random", &LinearRandomPicker::pick_random,
            R"(
            Pick random index with linear time decay probability.

            Args:
                start (int): Start index inclusive
                end (int): End index exclusive
                prioritize_end (bool, optional): Prioritize recent timestamps. Default: True

            Returns:
                int: Selected index
            )",
            py::arg("start"), py::arg("end"), py::arg("prioritize_end") = true);

    py::class_<ExponentialIndexRandomPicker>(m, "ExponentialIndexRandomPicker",
        "Picks an index with exponentially increasing (or decreasing) probability.")
        .def(py::init([](const bool use_gpu)
             {
                 return ExponentialIndexRandomPicker(use_gpu);
             }),
             R"(
            Initialize index based exponential time decay random picker.

            Args:
                use_gpu (bool): Should use GPU or not.
            )",
             py::arg("use_gpu") = false)

        .def("pick_random", &ExponentialIndexRandomPicker::pick_random,
            R"(
            Pick random index with index based exponential time decay probability.

            Args:
                start (int): Start index inclusive
                end (int): End index exclusive
                prioritize_end (bool, optional): Prioritize recent timestamps. Default: True

            Returns:
                int: Selected index
            )",
            py::arg("start"), py::arg("end"), py::arg("prioritize_end") = true);

    py::class_<UniformRandomPicker>(m, "UniformRandomPicker",
        "Picks an index with equal probability.")
        .def(py::init([](const bool use_gpu)
             {
                 return UniformRandomPicker(use_gpu);
             }),
             R"(
            Initialize uniform random picker.

            Args:
                use_gpu (bool): Should use GPU or not.
            )",
             py::arg("use_gpu") = false)

        .def("pick_random", &UniformRandomPicker::pick_random,
            R"(
            Pick random index with uniform probability.

            Args:
                start (int): Start index inclusive
                end (int): End index exclusive
                prioritize_end (bool, optional): Prioritize recent timestamps. Default: True

            Returns:
                int: Selected index
            )",
            py::arg("start"), py::arg("end"), py::arg("prioritize_end") = true);

    py::class_<WeightBasedRandomPicker>(m, "WeightBasedRandomPicker",
        "Picks an index from a slice of a cumulative weight array.")
        .def(py::init([](const bool use_gpu)
            {
                return WeightBasedRandomPicker(use_gpu);
            }),
            R"(
            Initialize a picker that samples from the weights you pass in.

            Args:
                use_gpu (bool): Should use GPU or not.
            )",
            py::arg("use_gpu") = false)

        .def("pick_random", [](const WeightBasedRandomPicker& picker, const std::vector<double>& cumulative_weights,
            const int group_start, const int group_end)
            {
                return picker.pick_random(cumulative_weights, group_start, group_end);
            },
            R"(
            Pick an index in [group_start, group_end) with probability proportional to its weight.

            The weights can follow any distribution. Pass their running totals, not the weights themselves.

            Args:
                cumulative_weights (List[float]): Running totals of the weights, in non-decreasing order
                group_start (int): Start index inclusive
                group_end (int): End index exclusive

            Returns:
                int: Selected index
        )",
        py::arg("cumulative_weights"), py::arg("group_start"), py::arg("group_end"));
}
