import os
import random
import time
from courier_planner import (
    knapsack_pack_parcels,
    merge_sort_parcels,
    nearest_neighbor_tsp,
)


def generate_synthetic_data(num_parcels: int, num_nodes: int = 25):
    nodes = ["Depot"] + [f"Zone_{i}" for i in range(1, num_nodes)]
    graph = {node: [] for node in nodes}

    # Build a connected random weighted graph
    for i in range(1, num_nodes):
        parent = nodes[random.randint(0, i - 1)]
        dist = random.randint(2, 15)
        graph[nodes[i]].append((parent, dist))
        graph[parent].append((nodes[i], dist))

    # Add extra cross-edges
    for _ in range(num_nodes):
        u, v = random.sample(nodes, 2)
        if u != v and all(nbr != v for nbr, _ in graph[u]):
            dist = random.randint(3, 20)
            graph[u].append((v, dist))
            graph[v].append((u, dist))

    parcels = [
        {
            "id": f"PKG_{i:04d}",
            "destination": random.choice(nodes[1:]),
            "weight": random.randint(1, 10),
            "value": random.randint(100, 1000),
            "priority": random.randint(1, 3),
            "deadline": random.randint(1, 24),
        }
        for i in range(num_parcels)
    ]
    return parcels, graph


def run_benchmarks():
    random.seed(42)
    sizes = [10, 50, 100, 250, 500]
    capacity = 100

    sort_times, dp_times, route_times, total_times = [], [], [], []

    print(f"{'Parcels (N)':<12} | {'Sort (ms)':<12} | {'Knapsack (ms)':<14} | {'Route (ms)':<12} | {'Total (ms)':<12}")
    print("-" * 72)

    for n in sizes:
        parcels, graph = generate_synthetic_data(n, num_nodes=30)

        t0 = time.perf_counter()
        sorted_p = merge_sort_parcels(parcels)
        t1 = time.perf_counter()

        _, packed_p, _ = knapsack_pack_parcels(sorted_p, capacity)
        t2 = time.perf_counter()

        stops = [p["destination"] for p in packed_p]
        nearest_neighbor_tsp(graph, "Depot", stops)
        t3 = time.perf_counter()

        s_ms = (t1 - t0) * 1000
        d_ms = (t2 - t1) * 1000
        r_ms = (t3 - t2) * 1000
        tot_ms = (t3 - t0) * 1000

        sort_times.append(s_ms)
        dp_times.append(d_ms)
        route_times.append(r_ms)
        total_times.append(tot_ms)

        print(f"{n:<12} | {s_ms:<12.3f} | {d_ms:<14.3f} | {r_ms:<12.3f} | {tot_ms:<12.3f}")

    # Generate runtime chart if matplotlib is available
    try:
        import matplotlib.pyplot as plt

        os.makedirs("outputs", exist_ok=True)
        plt.figure(figsize=(9, 5))
        plt.plot(sizes, sort_times, marker="o", label="Merge Sort O(n log n)")
        plt.plot(sizes, dp_times, marker="s", label="0/1 Knapsack DP O(nW)")
        plt.plot(sizes, route_times, marker="^", label="Dijkstra + NN TSP")
        plt.plot(sizes, total_times, marker="d", linestyle="--", label="Total Pipeline")

        plt.title("Mini-Courier Planner: Algorithmic Runtime Scaling")
        plt.xlabel("Number of Parcels (N)")
        plt.ylabel("Execution Time (milliseconds)")
        plt.grid(True, linestyle=":", alpha=0.7)
        plt.legend()
        plt.tight_layout()
        plt.savefig("outputs/runtime_chart.png", dpi=300)
        print("\nSaved runtime chart to outputs/runtime_chart.png")
    except ImportError:
        print("\nInstall matplotlib (`pip install matplotlib`) to generate runtime_chart.png.")


if __name__ == "__main__":
    run_benchmarks()