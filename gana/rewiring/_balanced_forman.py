"""Balanced Forman scores for one immutable NetworkX graph snapshot."""

import networkx as nx

DEFAULT_ENGINE = "rust"


class _Edge:
    """Triangle term and multiplicities of the chordless squares u-a-b-v-u."""

    def __init__(self, neighbors, u, v):
        left, right = neighbors[u], neighbors[v]
        lo, hi = sorted((len(left), len(right)))
        self.hi = hi
        self.left = {}
        self.right = {}
        self.touched = self.gamma = 0
        if lo == 1:
            self.base = self.value = 0.0
            return

        triangles = len(left & right)
        self.base = 2.0 / hi + 2.0 / lo - 2.0 + (2.0 / hi + 1.0 / lo) * triangles

        # A common neighbor would give the square a diagonal. Count each
        # remaining cross-edge once, updating the multiplicity on both sides.
        side_u = left - right
        side_v = right - left
        side_u.remove(v)
        side_v.remove(u)
        self.right = dict.fromkeys(side_v, 0)
        for a in side_u:
            hits = neighbors[a] & side_v
            self.left[a] = len(hits)
            if hits:
                self.touched += 1
                self.gamma = max(self.gamma, len(hits))
                for b in hits:
                    self.right[b] += 1
        for count in self.right.values():
            if count:
                self.touched += 1
                self.gamma = max(self.gamma, count)
        self.value = self.base
        if self.gamma:
            self.value += self.touched / (hi * self.gamma)

    def after_internal_add(self, a, b):
        # With both endpoint neighborhoods fixed, a missing cross-edge
        # creates exactly one square; any other addition changes nothing.
        if a in self.right and b in self.left:
            a, b = b, a
        if a not in self.left or b not in self.right:
            return self.value
        left, right = self.left[a], self.right[b]
        touched = self.touched + (left == 0) + (right == 0)
        gamma = max(self.gamma, left + 1, right + 1)
        return self.base + touched / (self.hi * gamma)


class _PythonGraph:
    def __init__(self, graph):
        self.edges = list(graph.edges)
        self.neighbors = {node: set(graph[node]) for node in graph}

    def values(self):
        return {edge: _Edge(self.neighbors, *edge).value for edge in self.edges}

    def trials(self, target, candidates):
        u, v = target
        shape = _Edge(self.neighbors, u, v)
        values = []
        for a, b in candidates:
            if u in (a, b) or v in (a, b):
                # A degree or triangle count can change. Recompute just u-v
                # and restore our private adjacency before the next trial.
                self.neighbors[a].add(b)
                self.neighbors[b].add(a)
                try:
                    values.append(_Edge(self.neighbors, u, v).value)
                finally:
                    self.neighbors[a].remove(b)
                    self.neighbors[b].remove(a)
            else:
                values.append(shape.after_internal_add(a, b))
        return values


class _RustGraph:
    def __init__(self, graph):
        from gana._rust import Graph

        # Don't sort the labels: NetworkX allows mixed, non-comparable types.
        self.index = {node: i for i, node in enumerate(graph)}
        self.edges = list(graph.edges)
        self.graph = Graph(len(graph), self._pairs(self.edges))

    def _pairs(self, edges):
        return [(self.index[a], self.index[b]) for a, b in edges]

    def values(self):
        return dict(zip(self.edges, self.graph.values(), strict=True))

    def trials(self, target, candidates):
        u, v = target
        return self.graph.trials(
            (self.index[u], self.index[v]), self._pairs(candidates)
        )


def snapshot(graph, engine):
    if graph.is_directed() or graph.is_multigraph():
        raise ValueError("Balanced Forman curvature requires a simple undirected graph")
    if nx.number_of_selfloops(graph):
        raise ValueError("Balanced Forman curvature does not support self-loops")
    if engine == "python":
        return _PythonGraph(graph)
    if engine == "rust":
        return _RustGraph(graph)
    raise ValueError(f"unsupported Balanced Forman engine: {engine}")
