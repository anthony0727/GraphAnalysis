"""Stochastic discrete Ricci flow with incremental Balanced Forman scoring."""

import networkx as nx
import numpy as np

from gana.rewiring import reference
from gana.rewiring._balanced_forman import DEFAULT_ENGINE, snapshot
from gana.rewiring.reference import (
    BALANCED_FORMAN,
    cartesian,
    find_max_edge,
    find_min_edge,
    stable_softmax,
)

__all__ = [
    "BALANCED_FORMAN",
    "SDRF",
    "BalancedFormanRicci",
    "balanced_forman_curvature",
    "cartesian",
    "curvature_factory",
    "find_max_edge",
    "find_min_edge",
    "stable_softmax",
]


def balanced_forman_curvature(graph, *, engine=DEFAULT_ENGINE):
    """Equation (3) of Topping et al. for a simple undirected graph, ignoring weights."""
    return snapshot(graph, engine).values()


class BalancedFormanRicci(reference.BalancedFormanRicci):
    def __init__(self, graph, *, engine=DEFAULT_ENGINE):
        super().__init__(graph)
        self.engine = engine

    def _score(self):
        scores = snapshot(self.G, self.engine)
        nx.set_edge_attributes(self.G, scores.values(), BALANCED_FORMAN)
        return scores

    def compute_ricci_curvature(self):
        self._score()
        return self.G


def curvature_factory(key, graph, *, engine=DEFAULT_ENGINE):
    if key == BALANCED_FORMAN:
        return BalancedFormanRicci(graph, engine=engine)
    # Classic Forman and Ollivier always use the original third-party adapters.
    return reference.curvature_factory(key, graph)


def _candidates(graph, target):
    # Keep first occurrence and orientation: the seed selects an index into
    # this sequence. A set of edges alone would change the trajectory.
    u, v = target
    candidates = {}
    right = [*graph[v], v]
    for a in [*graph[u], u]:
        for b in right:
            if a != b and not graph.has_edge(a, b):
                candidates.setdefault(frozenset((a, b)), (a, b))
    return list(candidates.values())


class SDRF(reference.SDRF):
    """NetworkX SDRF. Rust scores Balanced Forman trials by default."""

    def __init__(
        self,
        initial_G: nx.Graph,
        C_type: str = BALANCED_FORMAN,
        seed: int | None = None,
        *,
        engine=DEFAULT_ENGINE,
    ):
        self.C_type = C_type
        self.engine = engine
        self.C = curvature_factory(C_type, initial_G, engine=engine)
        self.rng = np.random.default_rng(seed)

    def _refresh(self):
        # Reconstruct only after a committed edit. NetworkX's copy order
        # affects the next tie break and the order of candidates.
        self.C = BalancedFormanRicci(self.C.G, engine=self.engine)
        self.C.compute_ricci_curvature()

    def step(self, tau: float = 100.0, c_plus: float = 5.0):
        if self.C_type != BALANCED_FORMAN:
            return super().step(tau=tau, c_plus=c_plus)

        graph = self.C.G
        scores = self.C._score()
        target = find_min_edge(graph.edges)
        if target is None:
            return 0.0
        candidates = _candidates(graph, target)
        if not candidates:
            return 0.0

        before = graph.edges[target][BALANCED_FORMAN]
        gains = np.asarray(scores.trials(target, candidates)) - before
        probabilities = stable_softmax(gains, tau)
        index = int(self.rng.choice(len(candidates), p=probabilities))
        chosen = candidates[index]
        print(f"adding {chosen}")
        graph.add_edge(*chosen, weight=1.0)
        self._refresh()

        removed = find_max_edge(self.C.G.edges, c_plus)
        if removed is not None:
            self.C.G.remove_edge(*removed)
            print(f"removing {removed}")
            self._refresh()
        return float(gains[index])


if __name__ == "__main__":
    from matplotlib import pyplot as plt

    community = nx.complete_graph(50)
    graph = nx.disjoint_union(community, community)
    graph.add_edges_from((i, i + len(community)) for i in range(3))

    nx.draw_kamada_kawai(graph, with_labels=True)
    plt.show()

    rewired = SDRF(graph).fit(30)
    nx.draw_kamada_kawai(rewired, with_labels=True)
    plt.show()
