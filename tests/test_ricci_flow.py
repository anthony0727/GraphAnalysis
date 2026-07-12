import networkx as nx
import numpy as np

from gana.rewiring.ricci_flow import (
    BALANCED_FORMAN,
    SDRF,
    balanced_forman_curvature,
    find_min_edge,
)


def test_balanced_forman_matches_canonical_cycles():
    for size, expected in [(3, 1.5), (4, 1.0), (5, 0.0)]:
        values = balanced_forman_curvature(nx.cycle_graph(size))
        np.testing.assert_allclose(list(values.values()), expected)

    complete = balanced_forman_curvature(nx.complete_graph(4))
    np.testing.assert_allclose(list(complete.values()), 4 / 3)


def test_sdrf_improves_barbell_bottleneck_without_removal():
    graph = nx.barbell_graph(5, 3)
    flow = SDRF(graph, seed=0)
    flow.C.compute_ricci_curvature()
    target = find_min_edge(flow.C.G.edges, BALANCED_FORMAN)
    old_curvature = flow.C.G.edges[target][BALANCED_FORMAN]
    edge_count = flow.C.G.number_of_edges()

    reported_improvement = flow.step(tau=1_000.0, c_plus=float('inf'))
    new_curvature = flow.C.G.edges[target][BALANCED_FORMAN]

    assert new_curvature > old_curvature
    assert flow.C.G.number_of_edges() == edge_count + 1
    assert np.isclose(reported_improvement, new_curvature - old_curvature)
