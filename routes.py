"""Persistence helpers for administrator-authored parking-road routes."""

import json
from pathlib import Path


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
