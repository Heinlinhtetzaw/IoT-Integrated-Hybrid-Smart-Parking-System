"""Persistence helpers for administrator-authored parking-road routes."""

import json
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


def load_routes(path):
    path = Path(path)
    if not path.exists():
        return []
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return normalize_routes(document.get("routes")) if isinstance(document, dict) else []


def save_routes(path, routes):
    path = Path(path)
    normalized_routes = normalize_routes(routes)
    path.write_text(
        json.dumps({"routes": normalized_routes}, indent=2) + "\n",
        encoding="utf-8",
    )
    return normalized_routes
