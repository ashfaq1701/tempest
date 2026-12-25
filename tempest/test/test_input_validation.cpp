// Invalid input must throw and leave the graph unchanged, not corrupt memory
// or silently return empty walks.

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "../src/data/enums.cuh"
#include "../src/proxies/Tempest.cuh"

namespace {

#ifdef HAS_CUDA
using GPU_USAGE_TYPES = ::testing::Types<
    std::integral_constant<bool, false>,
    std::integral_constant<bool, true>
>;
#else
using GPU_USAGE_TYPES = ::testing::Types<
    std::integral_constant<bool, false>
>;
#endif

void add_chain(const Tempest& graph) {
    const std::vector<int>     sources{0, 1, 2};
    const std::vector<int>     targets{1, 2, 3};
    const std::vector<int64_t> timestamps{10, 20, 30};
    graph.add_multiple_edges(
        sources.data(), targets.data(), timestamps.data(), sources.size());
}

template<typename T>
class InputValidationTest : public ::testing::Test {
protected:
    static Tempest make_graph(const bool weights, const bool node2vec) {
        return Tempest(/*is_directed=*/true, T::value, /*max_time_capacity=*/-1,
                       weights, node2vec);
    }

    // Runs the bias through all four entry points, as walk bias and as start bias.
    template<typename Check>
    static void for_each_sampling_call(
        const Tempest& graph, const RandomPickerType bias, Check check) {
        const RandomPickerType uniform = RandomPickerType::Uniform;
        const std::vector<int> seeds{0};
        for (const auto& [walk, start] :
             {std::pair{&bias, static_cast<const RandomPickerType*>(nullptr)},
              std::pair{&uniform, &bias}}) {
            check([&, walk = walk, start = start] { graph.get_random_walks_and_times_for_all_nodes(4, walk, 1, start); });
            check([&, walk = walk, start = start] { graph.get_random_walks_and_times_for_last_batch(4, walk, 1, start); });
            check([&, walk = walk, start = start] { graph.get_random_walks_and_times(4, walk, 4, start); });
            check([&, walk = walk, start = start] {
                graph.get_random_walks_and_times_for_nodes(
                    seeds.data(), seeds.size(), nullptr, 4, walk, 1, start);
            });
        }
    }
};

TYPED_TEST_SUITE(InputValidationTest, GPU_USAGE_TYPES);

TYPED_TEST(InputValidationTest, NegativeNodeIdThrowsAndAddsNothing) {
    const Tempest graph = this->make_graph(false, false);
    add_chain(graph);

    const std::vector<int>     good{4, 5};
    const std::vector<int>     bad{6, -1};
    const std::vector<int64_t> timestamps{40, 50};
    EXPECT_THROW(graph.add_multiple_edges(
        bad.data(), good.data(), timestamps.data(), 2), std::invalid_argument);
    EXPECT_THROW(graph.add_multiple_edges(
        good.data(), bad.data(), timestamps.data(), 2), std::invalid_argument);

    EXPECT_EQ(graph.get_edge_count(), 3u);
    EXPECT_EQ(graph.get_node_count(), 4u);
}

TYPED_TEST(InputValidationTest, NodeFeatureIdOutsideGraphThrows) {
    const Tempest graph = this->make_graph(false, false);
    const std::vector<float> features{1.0f, 2.0f};

    const std::vector<int> any{0};
    EXPECT_THROW(graph.set_node_features(any.data(), 1, features.data(), 2),
                 std::invalid_argument) << "empty graph";

    add_chain(graph);
    for (const int id : {-1, 4}) {
        EXPECT_THROW(graph.set_node_features(&id, 1, features.data(), 2),
                     std::invalid_argument) << "id " << id;
    }
    EXPECT_EQ(graph.node_feature_dim(), 0);

    const int highest = 3;
    EXPECT_NO_THROW(graph.set_node_features(&highest, 1, features.data(), 2));
    EXPECT_FLOAT_EQ(graph.node_features_dense()[3 * 2 + 1], 2.0f);
}

TYPED_TEST(InputValidationTest, BiasWithoutItsOptionThrows) {
    const Tempest plain = this->make_graph(false, false);
    const Tempest weighted = this->make_graph(true, false);
    add_chain(plain);
    add_chain(weighted);

    const auto throws = [](auto call) { EXPECT_THROW(call(), std::invalid_argument); };
    this->for_each_sampling_call(plain, RandomPickerType::ExponentialWeight, throws);
    this->for_each_sampling_call(plain, RandomPickerType::TemporalNode2Vec, throws);
    this->for_each_sampling_call(weighted, RandomPickerType::TemporalNode2Vec, throws);
}

TYPED_TEST(InputValidationTest, BiasWithItsOptionWorks) {
    const Tempest weighted = this->make_graph(true, false);
    const Tempest node2vec = this->make_graph(false, true);
    add_chain(weighted);
    add_chain(node2vec);

    const auto works = [](auto call) { EXPECT_NO_THROW(call()); };
    this->for_each_sampling_call(weighted, RandomPickerType::ExponentialWeight, works);
    this->for_each_sampling_call(node2vec, RandomPickerType::ExponentialWeight, works);
    this->for_each_sampling_call(node2vec, RandomPickerType::TemporalNode2Vec, works);
}

} // namespace
