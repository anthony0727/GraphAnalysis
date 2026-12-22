"""Time a fresh SDRF flow and a complete step, including NetworkX conversion."""

import gc
import io
import random
from argparse import ArgumentParser
from contextlib import redirect_stdout
from statistics import median
from time import perf_counter_ns

import networkx as nx

from gana.rewiring import reference, ricci_flow


def benchmark(size, rounds, engines):
    graph = nx.barabasi_albert_graph(size, 2, seed=731)
    order = list(engines)
    shuffle = random.Random(173).shuffle
    timings = {engine: [] for engine in order}
    expected = None
    for i in range(rounds + 1):  # First round warms imports and allocators.
        shuffle(order)
        for engine in order:
            gc.collect()
            with redirect_stdout(io.StringIO()):
                start = perf_counter_ns()
                if engine == "reference":
                    flow = reference.SDRF(graph, seed=114)
                elif engine == "default":
                    flow = ricci_flow.SDRF(graph, seed=114)
                else:
                    flow = ricci_flow.SDRF(graph, seed=114, engine=engine)
                result = flow.fit(iters=1)
                elapsed = (perf_counter_ns() - start) / 1e6
            state = list(result.edges(data=True))
            if expected is None:
                expected = state
            elif state != expected:
                raise AssertionError(f"{engine} returned a different graph")
            if i:
                timings[engine].append(elapsed)
            del flow, result
    for engine, times in timings.items():
        print(
            f"{engine}: median {median(times):.2f} ms; rounds (ms):",
            ", ".join(f"{t:.2f}" for t in times),
        )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--engines",
        nargs="+",
        choices=["reference", "python", "default"],
        default=["reference", "python", "default"],
    )
    args = parser.parse_args()
    if args.nodes < 3 or args.rounds < 1:
        parser.error("use at least 3 nodes and 1 round")
    benchmark(args.nodes, args.rounds, args.engines)
