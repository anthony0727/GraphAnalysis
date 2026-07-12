import numpy as np
import networkx as nx


def strong_collapse(mat):
    """Remove dominated rows and columns until the relation is irreducible.

    Strong Collapse for Persistence
    https://arxiv.org/pdf/1809.10945.pdf

    A row (or column) is dominated when its non-zero support is contained in
    another row's (or column's) support. Equal supports are collapsed
    deterministically, retaining the first representative.
    """
    relation = np.asarray(mat)
    if relation.ndim != 2:
        raise ValueError("strong_collapse expects a two-dimensional matrix")
    relation = relation.copy()

    def dominated_index(values):
        supports = values != 0
        for i in range(len(supports)):
            for j in range(len(supports)):
                if i == j:
                    continue
                if np.all(~supports[i] | supports[j]):
                    # For duplicates, keep the earliest representative.
                    if np.array_equal(supports[i], supports[j]) and i < j:
                        continue
                    return i
        return None

    while relation.shape[0] and relation.shape[1]:
        row = dominated_index(relation)
        if row is not None:
            relation = np.delete(relation, row, axis=0)
            continue

        column = dominated_index(relation.T)
        if column is not None:
            relation = np.delete(relation, column, axis=1)
            continue

        break

    return relation


if __name__ == '__main__':
    g = nx.lollipop_graph(10, 5)
    mat = nx.incidence_matrix(g).toarray()
    print(mat.shape)
    mat = strong_collapse(mat)
    print(mat.shape)
