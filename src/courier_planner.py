import heapq
import json
import os
from typing import Dict, List, Tuple


# PHASE 2A: MERGE SORT (PARCEL PRIORITIZATION)

def merge_sort_parcels(parcels: List[Dict]) -> List[Dict]:
    if len(parcels) <= 1:
        return parcels

    mid = len(parcels) // 2
    left = merge_sort_parcels(parcels[:mid])
    right = merge_sort_parcels(parcels[mid:])

    return _merge(left, right)


def _merge(left: List[Dict], right: List[Dict]) -> List[Dict]:
    merged = []
    i = j = 0

    while i < len(left) and j < len(right):
        left_key = (left[i]["priority"], left[i]["deadline"])
        right_key = (right[j]["priority"], right[j]["deadline"])

        if left_key <= right_key:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1

    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


# PHASE 2B: 0/1 KNAPSACK DP (BOX FILLING)

def knapsack_pack_parcels(
    parcels: List[Dict], capacity: int
) -> Tuple[int, List[Dict], List[List[int]]]:
    
    n = len(parcels)
    dp = [[0 for _ in range(capacity + 1)] for _ in range(n + 1)]

    for i in range(1, n + 1):
        weight = parcels[i - 1]["weight"]
        value = parcels[i - 1]["value"]
        for w in range(capacity + 1):
            if weight <= w:
                dp[i][w] = max(dp[i - 1][w], value + dp[i - 1][w - weight])
            else:
                dp[i][w] = dp[i - 1][w]

    selected_parcels = []
    w = capacity
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            selected_parcels.append(parcels[i - 1])
            w -= parcels[i - 1]["weight"]

    selected_parcels.reverse()
    return dp[n][capacity], selected_parcels, dp


# PHASE 3A: DIJKSTRA'S SHORTEST PATH

def dijkstra(
    graph: Dict[str, List[Tuple[str, float]]], start: str
) -> Tuple[Dict[str, float], Dict[str, str]]:
    
    distances = {node: float("inf") for node in graph}
    previous = {node: None for node in graph}
    distances[start] = 0.0

    min_heap = [(0.0, start)]

    while min_heap:
        current_dist, current_node = heapq.heappop(min_heap)

        if current_dist > distances[current_node]:
            continue

        for neighbor, weight in graph[current_node]:
            distance = current_dist + weight
            if distance < distances[neighbor]:
                distances[neighbor] = distance
                previous[neighbor] = current_node
                heapq.heappush(min_heap, (distance, neighbor))

    return distances, previous


def reconstruct_path(previous: Dict[str, str], start: str, target: str) -> List[str]:
    path = []
    curr = target
    while curr is not None:
        path.append(curr)
        if curr == start:
            break
        curr = previous[curr]
    return path[::-1]


# PHASE 3B: NEAREST-NEIGHBOR TSP APPROXIMATION

def nearest_neighbor_tsp(
    graph: Dict[str, List[Tuple[str, float]]], depot: str, stops: List[str]
) -> Tuple[List[str], List[str], float]:
    
    unique_stops = list(dict.fromkeys([s for s in stops if s != depot]))
    nodes_of_interest = [depot] + unique_stops

    dist_matrix: Dict[str, Dict[str, float]] = {}
    path_matrix: Dict[str, Dict[str, List[str]]] = {}

    for node in nodes_of_interest:
        dists, prevs = dijkstra(graph, node)
        dist_matrix[node] = dists
        path_matrix[node] = {
            dest: reconstruct_path(prevs, node, dest) for dest in nodes_of_interest
        }

    unvisited = set(unique_stops)
    current = depot
    stop_order = [depot]
    full_road_path = [depot]
    total_distance = 0.0

    while unvisited:
        next_stop = min(unvisited, key=lambda city: dist_matrix[current][city])
        total_distance += dist_matrix[current][next_stop]
        full_road_path.extend(path_matrix[current][next_stop][1:])
        stop_order.append(next_stop)
        unvisited.remove(next_stop)
        current = next_stop

    # Return to Depot
    total_distance += dist_matrix[current][depot]
    full_road_path.extend(path_matrix[current][depot][1:])
    stop_order.append(depot)

    return stop_order, full_road_path, total_distance


def run_courier_planner(
    parcels: List[Dict],
    graph: Dict[str, List[Tuple[str, float]]],
    truck_capacity: int,
    depot: str = "Depot",
    verbose: bool = True,
) -> Dict:
    
    sorted_parcels = merge_sort_parcels(parcels)

    
    max_value, packed_parcels, dp_table = knapsack_pack_parcels(
        sorted_parcels, truck_capacity
    )
    total_weight = sum(p["weight"] for p in packed_parcels)

    
    delivery_stops = [p["destination"] for p in packed_parcels]
    stop_order, full_road_path, total_distance = nearest_neighbor_tsp(
        graph, depot, delivery_stops
    )

    if verbose:
        print("=" * 60)
        print("MINI-COURIER PLANNER: EXECUTION REPORT")
        print("=" * 60)
        print(f"\n[1] PRIORITIZED PARCELS (Merge Sort - Total: {len(sorted_parcels)}):")
        for p in sorted_parcels:
            print(
                f"  - {p['id']} | Dest: {p['destination']:<10} | Wt: {p['weight']}kg | "
                f"Val: Rs.{p['value']} | Prio: {p['priority']} | Due: {p['deadline']}h"
            )

        print(f"\n[2] OPTIMIZED PACKING PLAN (0/1 Knapsack | Capacity: {truck_capacity}kg):")
        print(f"  Selected Parcels ({len(packed_parcels)}): {[p['id'] for p in packed_parcels]}")
        print(f"  Total Weight Used : {total_weight} / {truck_capacity} kg")
        print(f"  Total Delivery Val: Rs.{max_value}")

        print("\n[3] DELIVERY ROUTE PLAN (Dijkstra + Nearest-Neighbor TSP):")
        print(f"  Stop Sequence     : {' -> '.join(stop_order)}")
        print(f"  Full Road Path    : {' -> '.join(full_road_path)}")
        print(f"  Total Route Length: {total_distance:.2f} km")
        print("=" * 60)

    return {
        "sorted_parcels": sorted_parcels,
        "packed_parcels": packed_parcels,
        "max_value": max_value,
        "total_weight": total_weight,
        "stop_order": stop_order,
        "full_road_path": full_road_path,
        "total_distance": total_distance,
    }


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(base_dir, "datasets", "sample_parcels.json")

    with open(dataset_path, "r") as f:
        data = json.load(f)

    sample_graph = {
        node: [(nbr, wt) for nbr, wt in edges]
        for node, edges in data["graph"].items()
    }
    sample_parcels = data["parcels"]
    capacity = data.get("truck_capacity", 20)
    depot = data.get("depot", "Depot")

    run_courier_planner(sample_parcels, sample_graph, truck_capacity=capacity, depot=depot)