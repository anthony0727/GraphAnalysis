import numpy as np
import networkx as nx

import torch
from matplotlib import pyplot as plt
from torch.distributions import Categorical

from GraphRicciCurvature.FormanRicci import FormanRicci
from GraphRicciCurvature.OllivierRicci import OllivierRicci


def find_min_edge(edges, key='formanCurvature'):
    val = float('inf')
    target = None
    for e in edges:
        ricci = edges[e][key]
        if ricci < val:
            val = ricci
            target = e

    return target


def find_max_edge(edges, c_plus, key='formanCurvature'):
    val = -float('inf')
    target = None
    for e in edges:
        ricci = edges[e][key]
        if ricci > val and ricci > c_plus:
            val = ricci
            target = e

    return target


def cartesian(x, y):
    return [(i, j) for i in x for j in y]


def curvature_factory(key, graph):
    if key == 'formanCurvature':
        return FormanRicci(graph, verbose='ERROR')
    elif key == 'ricciCurvature':
        return OllivierRicci(graph, verbose='ERROR')
    raise ValueError(f'unsupported curvature type: {key}')


def stable_softmax(x, tau=1.0):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    x = tau * (x - np.max(x))
    x = np.exp(x)
    x = x / np.sum(x)

    return x


class SDRF:
    """
    implementation of stochastic discrete ricci flow

    UNDERSTANDING OVER-SQUASHING AND BOTTLENECKS ON GRAPHS VIA CURVATURE
    https://arxiv.org/pdf/2111.14522.pdf

    C stands for curvature
    """

    def __init__(
            self,
            initial_G: nx.Graph,
            C_type: str = 'formanCurvature',
    ):
        self.C_type = C_type
        self.C = curvature_factory(C_type, initial_G)

    def fit(self, iters=100):
        for t in range(iters):
            self.step()

        return self.C.G

    def step(
            self,
            tau: float = 100.,
            c_plus: float = 5.0
    ):
        # add edge
        self.C.compute_ricci_curvature()

        ij_edge = find_min_edge(self.C.G.edges, self.C_type)
        if ij_edge is None:
            return 0.0

        b0 = list(self.C.G.neighbors(ij_edge[0]))
        b1 = list(self.C.G.neighbors(ij_edge[1]))
        # subgraph = nx.complete_graph(list(b0)+list(b1))
        # subgraph.remove_edge(*ij_edge)
        # kl_edges = subgraph.edges
        candidates = {}
        for edge in cartesian(b0, b1):
            if edge[0] == edge[1] or self.C.G.has_edge(*edge):
                continue
            key = edge if self.C.G.is_directed() else frozenset(edge)
            candidates.setdefault(key, edge)
        kl_edges = list(candidates.values())
        if not kl_edges:
            return 0.0

        xs = np.zeros(len(kl_edges))
        old_ricci = self.C.G.edges[ij_edge][self.C_type]

        for i, kl_edge in enumerate(kl_edges):
            trial_graph = self.C.G.copy()
            trial_graph.add_edge(*kl_edge, weight=1.0)
            trial_curvature = curvature_factory(self.C_type, trial_graph)
            trial_curvature.compute_ricci_curvature()
            xs[i] = trial_curvature.G.edges[ij_edge][self.C_type] - old_ricci

        probs = stable_softmax(xs, tau)
        # idx = npr.multinomial(1, xs)
        self.dist = Categorical(probs=torch.as_tensor(probs, dtype=torch.float32))
        idx = int(self.dist.sample().item())

        # rewiring
        print(f'adding {kl_edges[idx]}')
        self.C.G.add_edge(*kl_edges[idx], weight=1.0)
        self.C = curvature_factory(self.C_type, self.C.G)
        self.C.compute_ricci_curvature()

        # remove edge
        e = find_max_edge(self.C.G.edges, c_plus, self.C_type)
        if e:
            self.C.G.remove_edge(*e)
            print(f'removing {e}')

        return float(xs[idx])


if __name__ == '__main__':
    _dk = dict(
        with_labels=True,
        # font_size=2,
        # node_size=5,
    )

    # graph = nx.newman_watts_strogatz_graph(32, 4, 0.1)
    # graph = nx.barbell_graph(100, 200)
    com1 = nx.complete_graph(50)
    com2 = nx.complete_graph(50)
    graph = nx.disjoint_union(com1, com2)
    graph.add_edge(0, len(com1))
    graph.add_edge(1, 1+len(com1))
    graph.add_edge(2, 2+len(com1))

    nx.draw_kamada_kawai(graph, **_dk)
    plt.show()

    algo = SDRF(graph)
    algo.fit(30)

    nx.draw_kamada_kawai(algo.C.G, **_dk)
    plt.show()
