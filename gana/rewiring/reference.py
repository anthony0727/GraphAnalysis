import numpy as np
import networkx as nx

BALANCED_FORMAN = 'balancedFormanCurvature'


def find_min_edge(edges, key=BALANCED_FORMAN):
    val = float('inf')
    target = None
    for e in edges:
        ricci = edges[e][key]
        if ricci < val:
            val = ricci
            target = e

    return target


def find_max_edge(edges, c_plus, key=BALANCED_FORMAN):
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


def balanced_forman_curvature(graph):
    """Return the paper's Balanced Forman curvature for every edge.

    This follows equation (3) in Topping et al. (ICLR 2022). The definition
    assumes a simple, undirected, unweighted graph.
    """
    if graph.is_directed() or graph.is_multigraph():
        raise ValueError('Balanced Forman curvature requires a simple undirected graph')
    if nx.number_of_selfloops(graph):
        raise ValueError('Balanced Forman curvature does not support self-loops')

    values = {}

    for u, v in graph.edges:
        neighbors_u = set(graph.neighbors(u)) - {v}
        neighbors_v = set(graph.neighbors(v)) - {u}
        d_i, d_j = graph.degree[u], graph.degree[v]
        if min(d_i, d_j) == 1:
            values[(u, v)] = 0.0
            continue

        d_max, d_min = max(d_i, d_j), min(d_i, d_j)
        triangles = len(neighbors_u & neighbors_v)

        # Endpoints of chordless four-cycles u-a-b-v-u. Excluding common
        # neighbours removes cycles with triangle diagonals.
        side_u = neighbors_u - neighbors_v
        side_v = neighbors_v - neighbors_u
        square_counts_u = [
            sum(graph.has_edge(a, b) for b in side_v) for a in side_u
        ]
        square_counts_v = [
            sum(graph.has_edge(a, b) for a in side_u) for b in side_v
        ]
        square_vertices = sum(count > 0 for count in square_counts_u)
        square_vertices += sum(count > 0 for count in square_counts_v)
        gamma_max = max(square_counts_u + square_counts_v, default=0)

        value = (
            (2.0 / d_max)
            + (2.0 / d_min)
            - 2.0
            + (2.0 / d_max + 1.0 / d_min) * triangles
        )
        if gamma_max > 0:
            value += square_vertices / (d_max * gamma_max)
        values[(u, v)] = float(value)

    return values


class BalancedFormanRicci:
    """Small adapter matching the curvature objects used by :class:`SDRF`."""

    def __init__(self, graph):
        self.G = nx.Graph(graph)

    def compute_ricci_curvature(self):
        nx.set_edge_attributes(
            self.G,
            balanced_forman_curvature(self.G),
            BALANCED_FORMAN,
        )
        return self.G


def curvature_factory(key, graph):
    if key == BALANCED_FORMAN:
        return BalancedFormanRicci(graph)
    if key == 'formanCurvature':
        try:
            from GraphRicciCurvature.FormanRicci import FormanRicci
        except ImportError as exc:
            raise ImportError(
                "Install the 'ricci' extra to use classic Forman curvature"
            ) from exc
        return FormanRicci(graph, verbose='ERROR')
    if key == 'ricciCurvature':
        try:
            from GraphRicciCurvature.OllivierRicci import OllivierRicci
        except ImportError as exc:
            raise ImportError(
                "Install the 'ricci' extra to use Ollivier-Ricci curvature"
            ) from exc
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
            C_type: str = BALANCED_FORMAN,
            seed: int | None = None,
    ):
        self.C_type = C_type
        self.C = curvature_factory(C_type, initial_G)
        self.rng = np.random.default_rng(seed)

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

        b0 = list(self.C.G.neighbors(ij_edge[0])) + [ij_edge[0]]
        b1 = list(self.C.G.neighbors(ij_edge[1])) + [ij_edge[1]]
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
        idx = int(self.rng.choice(len(kl_edges), p=probs))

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
            self.C = curvature_factory(self.C_type, self.C.G)
            self.C.compute_ricci_curvature()

        return float(xs[idx])


if __name__ == '__main__':
    from matplotlib import pyplot as plt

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
