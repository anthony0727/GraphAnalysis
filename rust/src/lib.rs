//! Balanced Forman scores. NetworkX labels, edge order and sampling stay in Python.
use pyo3::{exceptions::PyValueError, prelude::*};

type Edge = (usize, usize);

#[pyclass(frozen, module = "gana._rust")]
struct Graph {
    edges: Vec<Edge>,
    neighbors: Vec<Vec<usize>>,
}

#[pymethods]
impl Graph {
    #[new]
    fn new(size: usize, edges: Vec<Edge>) -> PyResult<Self> {
        let mut neighbors = vec![Vec::new(); size];
        for &(u, v) in &edges {
            if u >= size || v >= size || u == v {
                return Err(PyValueError::new_err("invalid edge"));
            }
            neighbors[u].push(v);
            neighbors[v].push(u);
        }
        for row in &mut neighbors {
            row.sort_unstable();
            if row.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(PyValueError::new_err("duplicate edge"));
            }
        }
        Ok(Self { edges, neighbors })
    }

    fn values(&self) -> Vec<f64> {
        let mut shape = Shape::new(self.neighbors.len());
        self.edges
            .iter()
            .map(|&edge| shape.score(self, edge, None))
            .collect()
    }

    fn trials(&self, target: Edge, candidates: Vec<Edge>) -> PyResult<Vec<f64>> {
        let (u, v) = target;
        let n = self.neighbors.len();
        if u >= n || v >= n || !self.adjacent(u, v) {
            return Err(PyValueError::new_err("target must be an edge"));
        }
        let mut shape = Shape::new(n);
        shape.score(self, target, None);
        let mut trial = Shape::new(n);
        let mut scores = Vec::with_capacity(candidates.len());
        for (a, b) in candidates {
            if a >= n || b >= n || a == b || self.adjacent(a, b) {
                return Err(PyValueError::new_err("candidate must be a missing edge"));
            }
            let value = if a == u || a == v || b == u || b == v {
                trial.score(self, target, Some((a, b)))
            } else {
                shape.after_internal(a, b)
            };
            scores.push(value);
        }
        Ok(scores)
    }
}

impl Graph {
    fn adjacent(&self, u: usize, v: usize) -> bool {
        self.neighbors[u].binary_search(&v).is_ok()
    }
}

// Only endpoint trials change the two neighborhoods. Treat the new edge as
// virtual so no trial can affect a later trial or the caller's graph.
fn other(node: usize, extra: Option<Edge>) -> Option<usize> {
    match extra {
        Some((a, b)) if node == a => Some(b),
        Some((a, b)) if node == b => Some(a),
        _ => None,
    }
}

// None: not on this side. Some(k): exclusive neighbor in k chordless squares.
// Clear just the previously used entries, not all n slots, between edges.
struct Side {
    nodes: Vec<usize>,
    counts: Vec<Option<usize>>,
}

impl Side {
    fn new(n: usize) -> Self {
        Self {
            nodes: Vec::new(),
            counts: vec![None; n],
        }
    }

    fn clear(&mut self) {
        for node in self.nodes.drain(..) {
            self.counts[node] = None;
        }
    }

    fn add(&mut self, node: usize) {
        self.nodes.push(node);
        self.counts[node] = Some(0);
    }
}

struct Shape {
    left: Side,
    right: Side,
    degree_max: usize,
    touched: usize,
    gamma: usize,
    base: f64,
}

impl Shape {
    fn new(n: usize) -> Self {
        Self {
            left: Side::new(n),
            right: Side::new(n),
            degree_max: 0,
            touched: 0,
            gamma: 0,
            base: 0.0,
        }
    }

    fn value(&self, touched: usize, gamma: usize) -> f64 {
        if gamma == 0 {
            self.base
        } else {
            self.base + touched as f64 / (self.degree_max * gamma) as f64
        }
    }

    fn score(&mut self, graph: &Graph, (u, v): Edge, extra: Option<Edge>) -> f64 {
        self.left.clear();
        self.right.clear();
        self.touched = 0;
        self.gamma = 0;
        let new_u = other(u, extra);
        let new_v = other(v, extra);
        let du = graph.neighbors[u].len() + usize::from(new_u.is_some());
        let dv = graph.neighbors[v].len() + usize::from(new_v.is_some());
        let degree_min = du.min(dv);
        self.degree_max = du.max(dv);
        if degree_min == 1 {
            self.base = 0.0;
            return self.base;
        }

        let mut triangles = 0;
        for a in graph.neighbors[u].iter().copied().chain(new_u) {
            if a == v {
                continue;
            }
            if new_v == Some(a) || graph.adjacent(v, a) {
                triangles += 1;
            } else {
                self.left.add(a);
            }
        }
        for b in graph.neighbors[v].iter().copied().chain(new_v) {
            if b != u && new_u != Some(b) && !graph.adjacent(u, b) {
                self.right.add(b);
            }
        }
        // The virtual edge touches u or v, so it cannot cross these sides.
        for &a in &self.left.nodes {
            let mut hits = 0;
            for &b in &graph.neighbors[a] {
                if let Some(count) = &mut self.right.counts[b] {
                    *count += 1;
                    hits += 1;
                }
            }
            self.left.counts[a] = Some(hits);
            self.touched += usize::from(hits > 0);
            self.gamma = self.gamma.max(hits);
        }
        for &b in &self.right.nodes {
            let hits = self.right.counts[b].unwrap();
            self.touched += usize::from(hits > 0);
            self.gamma = self.gamma.max(hits);
        }

        let hi = self.degree_max as f64;
        let lo = degree_min as f64;
        self.base = 2.0 / hi + 2.0 / lo - 2.0 + (2.0 / hi + 1.0 / lo) * triangles as f64;
        self.value(self.touched, self.gamma)
    }

    fn after_internal(&self, a: usize, b: usize) -> f64 {
        let crosses = self.left.counts[a]
            .zip(self.right.counts[b])
            .or_else(|| self.left.counts[b].zip(self.right.counts[a]));
        if let Some((left, right)) = crosses {
            let touched = self.touched + usize::from(left == 0) + usize::from(right == 0);
            self.value(touched, self.gamma.max(left + 1).max(right + 1))
        } else {
            self.value(self.touched, self.gamma)
        }
    }
}

#[pymodule]
fn _rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Graph>()
}
