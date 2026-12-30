"""Hop traversal, entity stance aggregation, and shared-trait discovery (§5.4)."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable

from icelake.models.graph import (
    NeighborInfo,
    NodeType,
    Polarity,
    RelationEdge,
    StanceSummary,
)


def node_key(node_type_value: str, node_id: str) -> str:
    """Adjacency map key: ``"type:id"``."""
    return f"{node_type_value}:{node_id}"


def cap_incident(
    nodes: Iterable[tuple[NodeType, str]], edges: Iterable[RelationEdge], limit: int
) -> tuple[RelationEdge, ...]:
    """Merge ranked neighborhoods. Shared edges consume a slot at both selected ends."""
    remaining = dict.fromkeys(nodes, limit)
    result = []
    for edge in sorted(
        dict.fromkeys(edges),
        key=lambda e: (
            -e.weight,
            e.dst_type is NodeType.ENTITY,
            e.src_type is NodeType.ENTITY,
            e.src_id,
            e.dst_id,
            e.verb,
        ),
    ):
        touched = {(edge.src_type, edge.src_id), (edge.dst_type, edge.dst_id)} & remaining.keys()
        if touched and all(remaining[node] > 0 for node in touched):
            result.append(edge)
            for node in touched:
                remaining[node] -= 1
    return tuple(result)


def group_incident(
    nodes: Iterable[tuple[NodeType, str]],
    edges: tuple[RelationEdge, ...],
    *,
    all_relations: bool = False,
) -> dict[tuple[NodeType, str], list[RelationEdge]]:
    """Index both ends of one frontier query, preserving original edge direction."""
    grouped: dict[tuple[NodeType, str], list[RelationEdge]] = {node: [] for node in nodes}
    for edge in edges:
        for node in ((edge.src_type, edge.src_id), (edge.dst_type, edge.dst_id)):
            if node in grouped:
                grouped[node].append(edge)
    for (kind, uid), bucket in grouped.items():
        if all_relations:
            bucket.sort(key=lambda e: (-e.weight, e.verb, e.src_id, e.dst_id))
            continue
        key = node_key(kind.value, uid)
        # A dozen verbs about one topic should only cost one destination.
        best: dict[tuple[NodeType, str], RelationEdge] = {}
        for edge in sorted(bucket, key=lambda e: (-e.weight, e.verb, e.src_id, e.dst_id)):
            best.setdefault(opposite_endpoint(edge, key), edge)
        bucket[:] = sorted(
            best.values(), key=lambda e: opposite_endpoint(e, key)[0] is NodeType.ENTITY
        )
    return grouped


def opposite_endpoint(edge: RelationEdge, current_key: str) -> tuple[NodeType, str]:
    """Follow an incident edge without reversing the statement it represents."""
    if current_key == node_key(edge.dst_type.value, edge.dst_id):
        return edge.src_type, edge.src_id
    return edge.dst_type, edge.dst_id


def hop_neighbors(
    seed_key: str,
    adjacency: dict[str, list[RelationEdge]],
    *,
    depth: int,
    fan_out_per_node: int,
    all_relations: bool = False,
) -> tuple[NeighborInfo, ...]:
    """Bounded BFS over pre-fetched adjacency lists.

    ``adjacency`` maps ``node_key`` to that node's weight-ranked incident edges.
    Depth is caller-capped; each hop expands only the top-weight edges (hub
    mitigation). Every discovered neighbor carries its relation path so callers can
    phrase provenance honestly.
    """
    results: list[NeighborInfo] = []
    seen_edges: set[tuple[NodeType, str, str, NodeType, str]] = set()
    visited: set[str] = {seed_key}
    queue: deque[tuple[str, tuple[RelationEdge, ...], float]] = deque([(seed_key, (), 0.0)])

    while queue:
        current_key, path, accumulated = queue.popleft()
        if len(path) >= depth:
            continue
        for edge in adjacency.get(current_key, [])[:fan_out_per_node]:
            kind, uid = opposite_endpoint(edge, current_key)
            child_key = node_key(kind.value, uid)
            # Debug paths show each recorded arrow once, even if its endpoint
            # was reached by another route. Only expand the shortest path.
            if all_relations:
                identity = (edge.src_type, edge.src_id, edge.verb, edge.dst_type, edge.dst_id)
                if identity in seen_edges:
                    continue
                seen_edges.add(identity)
            elif child_key in visited:
                continue
            steps = (*path, edge)
            child = NeighborInfo(
                node_type=kind,
                node_id=uid,
                strength=round(accumulated + edge.weight, 6),
                steps=steps,
                relation_path=tuple(step.verb for step in steps),
                evidence_fact_ids=tuple(
                    dict.fromkeys(fid for step in steps for fid in step.evidence_fact_ids)
                ),
            )
            results.append(child)
            if child_key in visited:
                continue
            visited.add(child_key)
            queue.append((child_key, steps, accumulated + edge.weight))

    return tuple(
        sorted(
            results,
            key=lambda n: (len(n.steps), n.node_type is NodeType.ENTITY, -n.strength, n.node_id),
        )
    )


def aggregate_stances(
    entity_slug: str,
    entity_name: str,
    edges: tuple[RelationEdge, ...],
) -> StanceSummary:
    """Group an entity's incident edges by polarity (Q5 honest co-presentation)."""
    positive: list[RelationEdge] = []
    negative: list[RelationEdge] = []
    other: list[RelationEdge] = []
    for edge in sorted(edges, key=lambda e: -e.weight):
        if edge.polarity is Polarity.POSITIVE:
            positive.append(edge)
        elif edge.polarity is Polarity.NEGATIVE:
            negative.append(edge)
        else:
            other.append(edge)
    total = sum(e.occurrences for e in edges)
    return StanceSummary(
        entity_slug=entity_slug,
        entity_name=entity_name,
        positive=tuple(positive),
        negative=tuple(negative),
        other=tuple(other),
        total_evidence=total,
    )


def jaccard_similarity[T](set_a: frozenset[T], set_b: frozenset[T]) -> float:
    """Set similarity for shared-trait discovery; merge-join friendly."""
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union


__all__ = [
    "aggregate_stances",
    "group_incident",
    "hop_neighbors",
    "jaccard_similarity",
    "node_key",
    "opposite_endpoint",
]
