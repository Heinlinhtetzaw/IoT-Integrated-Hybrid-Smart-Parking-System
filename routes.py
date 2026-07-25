"""Persistence helpers for administrator-authored parking-road routes."""

import json
import heapq
import math
from pathlib import Path


def route_endpoints(routes):
    """Return the valid start and end points from a collection of routes."""
    endpoints = []
    for route in routes:
        if isinstance(route, (list, tuple)) and len(route) >= 2:
            try:
                endpoints.extend((tuple(route[0]), tuple(route[-1])))
            except (IndexError, TypeError):
                continue
    return endpoints


def snap_to_route_endpoint(point, routes, radius=18):
    """Snap a point to the nearest saved road endpoint within ``radius`` pixels."""
    try:
        x, y = int(point[0]), int(point[1])
    except (IndexError, TypeError, ValueError):
        return None

    radius_squared = max(0, int(radius)) ** 2
    candidates = [
        (int(endpoint[0]), int(endpoint[1]))
        for endpoint in route_endpoints(routes)
        if isinstance(endpoint, (list, tuple)) and len(endpoint) >= 2
    ]
    if not candidates:
        return x, y
    closest = min(candidates, key=lambda endpoint: (endpoint[0] - x) ** 2 + (endpoint[1] - y) ** 2)
    if (closest[0] - x) ** 2 + (closest[1] - y) ** 2 <= radius_squared:
        return closest
    return x, y


def normalize_routes(raw_routes):
    routes = []
    if not isinstance(raw_routes, list):
        return routes
    for route in raw_routes:
        if not isinstance(route, (list, tuple)) or len(route) < 2:
            continue
        try:
            points = [[int(point[0]), int(point[1])] for point in route]
        except (IndexError, TypeError, ValueError):
            continue
        if len(set(map(tuple, points))) >= 2:
            routes.append(points)
    return routes


def normalize_entries(raw_entries):
    entries = []
    if not isinstance(raw_entries, list):
        return entries
    for index, entry in enumerate(raw_entries):
        if not isinstance(entry, dict):
            continue
        point = entry.get("point")
        try:
            normalized_point = [int(point[0]), int(point[1])]
        except (IndexError, TypeError, ValueError):
            continue
        entries.append({"id": str(entry.get("id") or f"E{index + 1}"), "point": normalized_point})
    return entries


def normalize_road_areas(raw_areas):
    areas = []
    if not isinstance(raw_areas, list):
        return areas
    for area in raw_areas:
        if not isinstance(area, (list, tuple)) or len(area) != 4:
            continue
        try:
            points = [[int(point[0]), int(point[1])] for point in area]
        except (IndexError, TypeError, ValueError):
            continue
        if len(set(map(tuple, points))) >= 3:
            areas.append(points)
    return areas


def load_routes(path):
    path = Path(path)
    if not path.exists():
        return []
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return normalize_routes(document.get("routes")) if isinstance(document, dict) else []


def load_entries(path):
    path = Path(path)
    if not path.exists():
        return []
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return normalize_entries(document.get("entries")) if isinstance(document, dict) else []


def load_road_areas(path):
    path = Path(path)
    if not path.exists():
        return []
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return normalize_road_areas(document.get("road_areas")) if isinstance(document, dict) else []


def save_routes(path, routes, entries=None, road_areas=None):
    path = Path(path)
    normalized_routes = normalize_routes(routes)
    normalized_entries = normalize_entries(entries or [])
    normalized_road_areas = normalize_road_areas(road_areas or [])
    document = {"routes": normalized_routes}
    if normalized_entries:
        document["entries"] = normalized_entries
    if normalized_road_areas:
        document["road_areas"] = normalized_road_areas
    path.write_text(
        json.dumps(document, indent=2) + "\n",
        encoding="utf-8",
    )
    return normalized_routes


def shortest_road_path(routes, start, end):
    """Return the shortest connected road route between two camera-space points.

    Start and end attach to their nearest authored road nodes. An empty result
    means no connected road network can guide the requested trip.
    """
    graph = build_road_graph(routes)
    if not graph:
        return [], math.inf

    try:
        start = tuple(map(int, start))
        end = tuple(map(int, end))
    except (TypeError, ValueError):
        return [], math.inf
    nodes = list(graph)
    start_node = min(nodes, key=lambda node: math.dist(start, node))
    end_node = min(nodes, key=lambda node: math.dist(end, node))
    distances = {start_node: 0.0}
    previous = {}
    queue = [(0.0, start_node)]
    while queue:
        current_distance, node = heapq.heappop(queue)
        if current_distance != distances.get(node):
            continue
        if node == end_node:
            break
        for neighbor, weight in graph[node]:
            candidate = current_distance + weight
            if candidate < distances.get(neighbor, math.inf):
                distances[neighbor] = candidate
                previous[neighbor] = node
                heapq.heappush(queue, (candidate, neighbor))
    if end_node not in distances:
        return [], math.inf

    nodes_on_path = [end_node]
    while nodes_on_path[-1] != start_node:
        nodes_on_path.append(previous[nodes_on_path[-1]])
    nodes_on_path.reverse()
    path = [start] + nodes_on_path + [end]
    compact_path = [path[0]]
    for point in path[1:]:
        if point != compact_path[-1]:
            compact_path.append(point)
    distance = (
        math.dist(start, start_node)
        + distances[end_node]
        + math.dist(end_node, end)
    )
    return compact_path, distance


def build_road_graph(routes):
    """Build a graph that automatically connects crossing road segments."""
    segments = [
        (tuple(first), tuple(second))
        for route in normalize_routes(routes)
        for first, second in zip(route, route[1:])
    ]
    split_points = [[first, second] for first, second in segments]
    for index, (first, second) in enumerate(segments):
        for other_index, (third, fourth) in enumerate(segments[index + 1:], index + 1):
            point = _segment_intersection(first, second, third, fourth)
            if point is not None:
                split_points[index].append(point)
                split_points[other_index].append(point)

    graph = {}
    for (first, second), points in zip(segments, split_points):
        points = sorted(set(points), key=lambda point: math.dist(first, point))
        for start, end in zip(points, points[1:]):
            weight = math.dist(start, end)
            if weight:
                graph.setdefault(start, []).append((end, weight))
                graph.setdefault(end, []).append((start, weight))
    return graph


def slot_access_point(slot, routes):
    """Return the bay edge facing the nearest reachable road node."""
    try:
        x, y, width, height = (float(slot[key]) for key in ("x", "y", "w", "h"))
    except (KeyError, TypeError, ValueError):
        return None
    center = (x + width / 2, y + height / 2)
    nodes = list(build_road_graph(routes))
    if not nodes:
        return tuple(map(int, center))
    node = min(nodes, key=lambda candidate: math.dist(center, candidate))
    dx, dy = node[0] - center[0], node[1] - center[1]
    if dx == 0 and dy == 0:
        return tuple(map(int, center))
    scale = min((width / 2) / abs(dx) if dx else math.inf, (height / 2) / abs(dy) if dy else math.inf)
    return int(round(center[0] + dx * scale)), int(round(center[1] + dy * scale))


def _segment_intersection(first, second, third, fourth):
    x1, y1 = first
    x2, y2 = second
    x3, y3 = third
    x4, y4 = fourth
    denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if denominator == 0:
        return None
    first_cross = x1 * y2 - y1 * x2
    second_cross = x3 * y4 - y3 * x4
    x = (first_cross * (x3 - x4) - (x1 - x2) * second_cross) / denominator
    y = (first_cross * (y3 - y4) - (y1 - y2) * second_cross) / denominator
    if (
        min(x1, x2) - 1e-6 <= x <= max(x1, x2) + 1e-6
        and min(y1, y2) - 1e-6 <= y <= max(y1, y2) + 1e-6
        and min(x3, x4) - 1e-6 <= x <= max(x3, x4) + 1e-6
        and min(y3, y4) - 1e-6 <= y <= max(y3, y4) + 1e-6
    ):
        return int(round(x)), int(round(y))
    return None
