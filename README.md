# GraphAnalysis
my tools for graph analysis

[Graph rewiring atlas · 36 examples](#graph-rewiring-atlas) ·
[Original handwritten Python](original/) · [Tests and benchmarks](#tests-and-benchmarks)

## Run SDRF

**[Rust](rust/src/lib.rs) is the default engine** for Balanced Forman
curvature and candidate edge scoring. The [Python API](gana/rewiring/ricci_flow.py)
still handles NetworkX labels, edge order and seeded sampling.

From a checkout, install with Python 3.10+, Rust and Cargo. The normal
install builds the native extension in release mode. No extra or engine
flag is needed.

```bash
uv sync --locked
```

```python
import networkx as nx
from gana.rewiring.ricci_flow import SDRF

graph = nx.barbell_graph(5, 3)
flow = SDRF(graph, seed=0)
flow.step(tau=1000, c_plus=float("inf"))  # adds (4, 6)
assert flow.C.G.has_edge(4, 6) and not graph.has_edge(4, 6)
```

`SDRF` uses the Balanced Forman curvature defined in the cited
paper. This matters: the classic Forman curvature from
`GraphRicciCurvature` does not score the triangle/four-cycle additions used by
the paper's rewiring rule, so it can leave a bottleneck edge unchanged. The
classic Forman and Ollivier alternatives remain available through the optional
`ricci` extra on Python versions supported by that dependency.

The regression suite checks the paper's canonical cycle values (`C3=1.5`,
`C4=1`, `C5=0`). On `networkx.barbell_graph(5, 3)` with seed 0 and no edge
removal, one SDRF step adds `(4, 6)` and raises the selected bottleneck edge
`(4, 5)` from `-0.6` to `0.1667`. This is a structural curvature result; it is
not by itself evidence of better downstream GNN accuracy.

## Graph rewiring atlas

**[Open the 14-page PDF](examples/atlas/atlas.pdf)**

The first 12 sheets show **36 graphs before and after SDRF** (Balanced
Forman curvature, seed 0). The last two compare different ways to rewire
the same graph. Nodes stay in place. Thicker lines mark new edges.
Select a sheet to enlarge it.

### What changes when you add one edge?

Adding a chord to each ring raises the target edge’s curvature from 0 to 1.
The **minimum** curvature rises from 0 to ⅓ on the pentagon and hexagon,
but falls to −⅓ on the heptagon.

<p align="center">
  <a href="examples/atlas/01.png"><img width="384" src="examples/atlas/01.png" alt="01. Square, triangular prism and matched cliques: every legal first move lowers the target edge’s curvature."></a>
  <a href="examples/atlas/02.png"><img width="384" src="examples/atlas/02.png" alt="02. Pentagon, hexagon and heptagon: the same local gain leaves the heptagon with a negative minimum."></a>
</p>

<p align="center">
  <a href="examples/atlas/03.png"><img width="384" src="examples/atlas/03.png" alt="03. Bow tie, fork and Atlas 141: an improved target can hide a worse bottleneck or longer random walks."></a>
  <a href="examples/atlas/04.png"><img width="384" src="examples/atlas/04.png" alt="04. A ring, crossed ring and clique with a path have 2, 16 and 1 shortest routes of length five."></a>
</p>

### Cliques, trees and hubs

On the star, three new edges cut the mean distance from 1.80 to 1.73 hops.
But the average random-walk round trip rises from 32.40 to 33.55 steps.

<p align="center">
  <a href="examples/atlas/05.png"><img width="384" src="examples/atlas/05.png" alt="05. The triangle stays unchanged. The grid and binary tree each lose one hop of diameter."></a>
  <a href="examples/atlas/06.png"><img width="384" src="examples/atlas/06.png" alt="06. Two cliques linked by a bridge, a three-edge path or two disjoint edges."></a>
</p>

<p align="center">
  <a href="examples/atlas/07.png"><img width="384" src="examples/atlas/07.png" alt="07. A path gains triangles, while a ring of cliques gains a second link at each seam."></a>
  <a href="examples/atlas/08.png"><img width="384" src="examples/atlas/08.png" alt="08. Star, wheel and friendship graph: the star has shorter paths but longer random-walk round trips."></a>
</p>

### Regular graphs, random graphs and social networks

The cube, octahedron and icosahedron give three different outcomes:
a loss, a tie and a gain on the target edge. In the social networks,
the new edges are hypothetical, not observed ties.

<p align="center">
  <a href="examples/atlas/09.png"><img width="384" src="examples/atlas/09.png" alt="09. The target curvature falls on the cube, stays flat on the octahedron and rises on the icosahedron."></a>
  <a href="examples/atlas/10.png"><img width="384" src="examples/atlas/10.png" alt="10. One addition lowers the normalized spectral gap on the utility, Petersen and Heawood graphs."></a>
</p>

<p align="center">
  <a href="examples/atlas/11.png"><img width="384" src="examples/atlas/11.png" alt="11. Three additions each on 18-node Erdős–Rényi, Watts–Strogatz and Barabási–Albert graphs."></a>
  <a href="examples/atlas/12.png"><img width="384" src="examples/atlas/12.png" alt="12. Hypothetical ties on the Florentine families, Zachary’s karate club and Davis Southern women networks."></a>
</p>

### What if we added a different edge?

On the six-node fork, SDRF adds **1–4**. That improves its target, but
the minimum curvature drops from −⅓ to −½. Adding **2–3** instead leaves
no edge with negative curvature.

<p align="center">
  <a href="examples/atlas/13.png"><img width="384" src="examples/atlas/13.png" alt="13. The same target with two legal additions on the fork, two linked cliques and Atlas 141."></a>
  <a href="examples/atlas/14.png"><img width="384" src="examples/atlas/14.png" alt="14. Step 18 between two 50-node cliques: adding 25–50 lowers minimum curvature, while 25–55 raises it."></a>
</p>

## Tests and benchmarks

The [previous Python implementation](gana/rewiring/reference.py) is
unchanged from [`7ff9950`](https://github.com/anthony0727/GraphAnalysis/blob/7ff9950bd5fb8767d52e57e3604db62afe7f4719/gana/rewiring/ricci_flow.py).
It copies the graph and scores every edge for each candidate. The new
engine scores just the target edge for each trial and updates the whole
graph only after an edit.

The [comparison tests](tests/test_incremental.py) check 12,342 edge
scores across all 1,253 simple graphs through seven vertices up to
isomorphism, 3,836 candidate scores and 48 seeded three-step runs per
engine. They also check that ordinary calls reach Rust.

```bash
uv run --locked --extra test pytest -q
uv run --locked benchmarks/step.py --nodes 4096 --rounds 7 --engines python default
```

The benchmark times one complete step, including NetworkX conversion.
It checks that the incremental Python and default Rust engines return
the same ordered edges and attributes before reporting times.

## Original 2022 plots

[`original/`](original/) preserves the [April 8, 2023 source tree](https://github.com/anthony0727/GraphAnalysis/tree/ef6530466bca38d94fe4604b402a22da36462d97)
byte for byte. It is not part of the installed package.

<img width="300" alt="Screen Shot 2022-05-31 at 3 29 44 PM" src="https://user-images.githubusercontent.com/36752646/171113626-afd56f00-9bb6-48d8-b39a-532d310b212e.png">

<img width="300" alt="Screen Shot 2022-05-31 at 3 29 50 PM" src="https://user-images.githubusercontent.com/36752646/171113565-8cb61d81-ed87-43b9-ba7c-f61c272dc797.png">

## Reference

1. Topping, Jake, et al. "Understanding over-squashing and bottlenecks on graphs via curvature." arXiv preprint arXiv:2111.14522 (2021).
1. https://github.com/saibalmars/GraphRicciCurvature
