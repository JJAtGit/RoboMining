"""Route planning over the site-map waypoint graph (no ROS imports)."""
from __future__ import annotations

import heapq
import math


class SiteGraph:
    def __init__(self, site_map: dict):
        self.site_map = site_map
        self.nodes = {n: tuple(v["xyz"]) for n, v in site_map["nodes"].items()}
        self.zones = {n: v["zone"] for n, v in site_map["nodes"].items()}
        # two-way traffic on the haul ramp keeps right: half a lane (a quarter of the ramp
        # width) right of the centreline in the direction of travel
        self.ramp_lane_offset = site_map.get("pit", {}).get("ramp_width", 0.0) / 4.0
        self.adj: dict[str, list[tuple[str, float]]] = {n: [] for n in self.nodes}
        for a, b, d in site_map["edges"]:
            self.adj[a].append((b, d))
            self.adj[b].append((a, d))

    def xyz(self, name: str) -> tuple:
        if name not in self.nodes:
            raise KeyError(f"unknown site node '{name}'")
        return self.nodes[name]

    def nearest_node(self, pos) -> str:
        """Closest node, with height differences weighted so a robot on the
        surface never snaps to a pit-floor node directly below the rim."""
        x, y, z = pos
        return min(self.nodes, key=lambda n: math.hypot(self.nodes[n][0] - x, self.nodes[n][1] - y)
                   + 4.0 * abs(self.nodes[n][2] - z))

    def shortest_path(self, start: str, goal: str) -> tuple[list[str], float]:
        if start == goal:
            return [start], 0.0
        dist, prev = {start: 0.0}, {}
        pq = [(0.0, start)]
        while pq:
            d, n = heapq.heappop(pq)
            if n == goal:
                break
            if d > dist[n]:
                continue
            for m, w in self.adj[n]:
                nd = d + w
                if nd < dist.get(m, math.inf):
                    dist[m], prev[m] = nd, n
                    heapq.heappush(pq, (nd, m))
        if goal not in dist:
            raise ValueError(f"no route from {start} to {goal}")
        path = [goal]
        while path[-1] != start:
            path.append(prev[path[-1]])
        return path[::-1], dist[goal]

    def route_from(self, pos, goal: str) -> tuple[list[str], float]:
        """Path from an arbitrary position: hop to the nearest node, then graph route."""
        start = self.nearest_node(pos)
        path, d = self.shortest_path(start, goal)
        sx, sy, sz = self.nodes[start]
        return path, d + math.dist(pos, (sx, sy, sz))
