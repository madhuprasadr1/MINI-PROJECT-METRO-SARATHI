"""Look up stations and compute a route from the supplied network CSVs."""
import argparse
import csv
import heapq
import json


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def route(nodes, edges, start, end):
    lookup = {}
    for node in nodes:
        for name in [node["node_id"], node["station_code"], node["station_name"], *node.get("alt_names", "").split("|")]:
            if name:
                lookup.setdefault(name.casefold(), set()).add(node["node_id"])
    starts, ends = lookup.get(start.casefold()), lookup.get(end.casefold())
    if not starts or not ends:
        raise ValueError("Station or node not found")
    graph = {}
    for e in edges:
        cost = float(e["total_time_min"])
        if cost < 0:
            raise ValueError("Negative edge weight")
        graph.setdefault(e["source_node_id"], []).append((e["target_node_id"], cost))
    queue = [(0.0, n, [n]) for n in sorted(starts)]
    heapq.heapify(queue)
    visited = set()
    while queue:
        cost, node, path = heapq.heappop(queue)
        if node in visited:
            continue
        visited.add(node)
        if node in ends:
            names = {n["node_id"]: n["station_name"] for n in nodes}
            return {"minutes": cost, "nodes": path, "stations": [names.get(n, n) for n in path]}
        for nxt, weight in graph.get(node, []):
            if nxt not in visited:
                heapq.heappush(queue, (cost+weight, nxt, path+[nxt]))
    raise ValueError("No route found")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nodes", required=True)
    p.add_argument("--edges", required=True)
    p.add_argument("--from", dest="start", required=True)
    p.add_argument("--to", dest="end", required=True)
    a = p.parse_args()
    print(json.dumps(route(read_csv(a.nodes), read_csv(a.edges), a.start, a.end), indent=2))


if __name__ == "__main__":
    main()
