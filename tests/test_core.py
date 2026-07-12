import networkx as nx
import numpy as np

from gana.measures import homophily_index
from gana.rewiring.strong_collapse import strong_collapse


def test_homophily_handles_empty_and_isolated_nodes():
    assert homophily_index(nx.Graph()) == 0.0

    graph = nx.Graph()
    graph.add_node(0, label="a")
    assert homophily_index(graph, key="label") == 0.0


def test_homophily_averages_same_label_neighbours():
    graph = nx.path_graph(3)
    nx.set_node_attributes(graph, {0: "a", 1: "a", 2: "b"}, "label")
    assert homophily_index(graph, key="label") == 0.5


def test_strong_collapse_retains_one_duplicate_representative():
    collapsed = strong_collapse(np.ones((2, 2), dtype=int))
    np.testing.assert_array_equal(collapsed, np.ones((1, 1), dtype=int))


def test_strong_collapse_removes_dominated_rows_and_columns():
    relation = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 1]])
    collapsed = strong_collapse(relation)
    assert collapsed.shape[0] < relation.shape[0]
    assert collapsed.shape[1] < relation.shape[1]


def test_strong_collapse_rejects_non_matrix_input():
    with np.testing.assert_raises(ValueError):
        strong_collapse(np.ones(3))
