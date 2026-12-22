"""Compare both engines to the July 2026 Python code, not to each other."""

import io
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from fractions import Fraction
from itertools import combinations
from unittest.mock import patch

import networkx as nx
import numpy as np
import pytest

from gana import _rust
from gana.rewiring import reference, ricci_flow
from gana.rewiring._balanced_forman import snapshot


@pytest.fixture(params=["python", "rust"])
def engine(request):
    return request.param


def exact_curvature(graph, u, v):
    """Independent count: enumerate induced 4-cycles and use rational arithmetic."""
    lo, hi = sorted((graph.degree[u], graph.degree[v]))
    if lo == 1:
        return Fraction(0)
    rest = [w for w in graph if w not in (u, v)]
    triangles = sum(w in graph[u] and w in graph[v] for w in rest)
    counts = Counter()
    for a, b in combinations(rest, 2):
        if b not in graph[a]:
            continue
        sides = (a in graph[u], b in graph[u], a in graph[v], b in graph[v])
        if sides in ((True, False, False, True), (False, True, True, False)):
            counts.update((a, b))

    value = Fraction(2, hi) + Fraction(2, lo) - 2
    value += (Fraction(2, hi) + Fraction(1, lo)) * triangles
    if counts:
        value += Fraction(len(counts), hi * max(counts.values()))
    return value


def bits(values):
    return np.asarray(list(values), dtype=np.float64).view(np.uint64)


def test_atlas_curvatures_and_trial_scores(engine):
    edges = trials = 0
    for graph in nx.graph_atlas_g():
        expected = reference.balanced_forman_curvature(graph)
        actual = ricci_flow.balanced_forman_curvature(graph, engine=engine)
        assert list(actual) == list(expected)
        np.testing.assert_array_equal(bits(actual.values()), bits(expected.values()))
        for edge, value in actual.items():
            assert abs(float(exact_curvature(graph, *edge)) - value) < 2e-15
            edges += 1

        if len(graph) > 6:
            continue
        scores = snapshot(graph, engine)
        for target in graph.edges:
            candidates = ricci_flow._candidates(graph, target)
            brute_force = []
            for a, b in candidates:
                trial = graph.copy()
                trial.add_edge(a, b, weight=1.0)
                brute_force.append(reference.balanced_forman_curvature(trial)[target])
                trials += 1
            np.testing.assert_array_equal(
                bits(scores.trials(target, candidates)), bits(brute_force)
            )
    assert (edges, trials) == (12342, 3836)


def fixtures():
    mixed = nx.relabel_nodes(nx.barbell_graph(4, 1), {0: ("pair", 0), 1: "one"})
    mixed.graph["name"] = "mixed labels"
    nx.set_node_attributes(mixed, {node: str(node) for node in mixed}, "tag")
    nx.set_edge_attributes(
        mixed, {e: -2.0 if i % 2 else 0.0 for i, e in enumerate(mixed.edges)}, "weight"
    )
    mixed.edges[next(iter(mixed.edges))]["tag"] = "keep"
    directed = nx.DiGraph(nx.cycle_graph(5))
    multi = nx.MultiDiGraph(directed)
    multi.add_edge(0, 1, weight=3.0)
    return [
        nx.Graph(),
        nx.empty_graph(4),
        nx.path_graph(6),
        nx.star_graph(9),
        nx.cycle_graph(3),
        nx.cycle_graph(4),
        nx.cycle_graph(5),
        nx.complete_graph(6),
        nx.complete_bipartite_graph(3, 5),
        nx.barbell_graph(5, 3),
        nx.diamond_graph(),
        nx.disjoint_union(nx.cycle_graph(4), nx.path_graph(3)),
        nx.karate_club_graph(),
        mixed,
        directed,
        multi,
    ]


def graph_state(graph):
    return deepcopy(
        (
            graph.graph,
            list(graph.nodes(data=True)),
            [(u, list(graph[u])) for u in graph],
            list(graph.edges(data=True)),
        )
    )


def trace(flow, tau, c_plus):
    log = io.StringIO()
    with redirect_stdout(log):
        steps = [(flow.step(tau, c_plus), graph_state(flow.C.G)) for _ in range(3)]
    return steps, log.getvalue(), flow.rng.random()


@pytest.mark.parametrize(
    "seed,tau,c_plus", [(0, 100, float("inf")), (47, 0, -2), (114, 1000, 0)]
)
def test_seeded_trajectories(engine, seed, tau, c_plus):
    for graph in fixtures():
        before = graph_state(graph)
        expected = reference.SDRF(graph, seed=seed)
        actual = ricci_flow.SDRF(graph, seed=seed, engine=engine)
        assert trace(actual, tau, c_plus) == trace(expected, tau, c_plus)
        assert graph_state(graph) == before


def test_invalid_graphs(engine):
    for graph in (nx.DiGraph(), nx.MultiGraph(), nx.MultiDiGraph(), nx.Graph([(1, 1)])):
        with pytest.raises(ValueError) as original:
            reference.balanced_forman_curvature(graph)
        with pytest.raises(ValueError) as optimized:
            ricci_flow.balanced_forman_curvature(graph, engine=engine)
        assert str(original.value) == str(optimized.value)


def test_default_never_copies_a_graph_per_candidate():
    graph = nx.barbell_graph(5, 3)
    flow = ricci_flow.SDRF(graph, seed=0)
    with patch.object(nx.Graph, "copy", side_effect=AssertionError("unexpected copy")):
        result = flow.fit(iters=1)
    assert result.has_edge(4, 6)
    assert not graph.has_edge(4, 6)


def test_sampling_uses_the_same_ordered_gains(engine):
    # A seeded draw can coincide even if one of the other probabilities is off.
    for graph in (
        nx.barbell_graph(5, 3),
        nx.complete_bipartite_graph(3, 5),
        nx.diamond_graph(),
    ):
        with patch.object(
            reference, "stable_softmax", wraps=reference.stable_softmax
        ) as original:
            reference.SDRF(graph, seed=4).step(tau=2.5)
        with patch.object(
            ricci_flow, "stable_softmax", wraps=ricci_flow.stable_softmax
        ) as optimized:
            ricci_flow.SDRF(graph, seed=4, engine=engine).step(tau=2.5)
        np.testing.assert_array_equal(
            bits(optimized.call_args.args[0]), bits(original.call_args.args[0])
        )


def test_optional_classic_backend_uses_reference_step():
    with (
        patch.object(reference, "curvature_factory"),
        patch.object(reference.SDRF, "step") as step,
    ):
        flow = ricci_flow.SDRF(nx.path_graph(3), C_type="formanCurvature")
        flow.step(tau=7.0, c_plus=2.0)
        step.assert_called_once_with(tau=7.0, c_plus=2.0)


def test_normal_calls_use_the_native_kernel():
    graph = nx.path_graph(3)
    with patch.object(_rust, "Graph", wraps=_rust.Graph) as native:
        assert ricci_flow.balanced_forman_curvature(graph) == {(0, 1): 0.0, (1, 2): 0.0}
        native.assert_called_once()
        native.reset_mock()
        ricci_flow.SDRF(graph, seed=0).fit(iters=1)
        native.assert_called()


def test_unknown_engine_fails():
    with pytest.raises(ValueError, match="engine"):
        ricci_flow.balanced_forman_curvature(nx.Graph(), engine="typo")
