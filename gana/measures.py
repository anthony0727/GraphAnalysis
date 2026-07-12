import networkx as nx


def homophily_index(graph, key='class'):
    """Return the mean per-node fraction of same-labelled neighbours.

    Isolated nodes contribute ``0`` rather than making the metric undefined.
    An empty graph also has homophily ``0``.
    """
    def f(node):
        ret = 0.
        ns = nx.all_neighbors(graph, node)
        for n in ns:
            if graph.nodes[node][key] == graph.nodes[n][key]:
                ret += 1

        return ret

    h = 0.
    for i in graph.nodes:
        d = graph.degree[i]
        n = f(i)
        h += (n / d) if d else 0.0

    h = h / len(graph.nodes) if graph.nodes else 0.0

    return h
