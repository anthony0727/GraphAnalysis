# GraphAnalysis
my tools for graph analysis

[Graph rewiring atlas · 36 examples](#graph-rewiring-atlas)

```bash
uv sync --extra test
uv run pytest
```

`SDRF` now defaults to the Balanced Forman curvature defined in the cited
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

## Original 2022 plots

<img width="300" alt="Screen Shot 2022-05-31 at 3 29 44 PM" src="https://user-images.githubusercontent.com/36752646/171113626-afd56f00-9bb6-48d8-b39a-532d310b212e.png">

<img width="300" alt="Screen Shot 2022-05-31 at 3 29 50 PM" src="https://user-images.githubusercontent.com/36752646/171113565-8cb61d81-ed87-43b9-ba7c-f61c272dc797.png">

## Reference

1. Topping, Jake, et al. "Understanding over-squashing and bottlenecks on graphs via curvature." arXiv preprint arXiv:2111.14522 (2021).
1. https://github.com/saibalmars/GraphRicciCurvature
