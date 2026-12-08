"""Connectivity and coverage diagnostics for valid, non-burn-in comparisons."""


def analyze_graph(comparisons, sample_ids, anchor_ids=()):
    """Build an undirected graph over all supplied sample IDs, including isolated nodes.
    
    Only valid non-burn-in, positive-weight comparisons create edges. Repeated
    comparisons increase comparison_counts but not unique_opponent_counts. DFS
    labels actual connected components; high degree alone does not imply connectivity.
    An Anchor path means at least one fixed reference is reachable in the same
    component. Graph results guide scheduling/diagnosis, not the global stopping rule."""
    # Imported IDs preserve isolated samples that never appear in comparisons.
    nodes = list(dict.fromkeys(sample_ids))
    neighbors = {node: set() for node in nodes}
    counts = dict.fromkeys(nodes, 0)
    for row in comparisons:
        if row.get("is_burn_in") or float(row.get("weight", 1.0)) <= 0:
            continue
        a = row.get("sample_a", row.get("video1"))
        b = row.get("sample_b", row.get("video2"))
        if a not in neighbors or b not in neighbors or a == b:
            continue
        neighbors[a].add(b)
        neighbors[b].add(a)
        counts[a] += 1
        counts[b] += 1
    # DFS computes real components; repeated edges do not add unique opponents.
    labels = {}
    components = []
    for start in nodes:
        if start in labels:
            continue
        label = len(components)
        stack = [start]
        labels[start] = label
        component = []
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbor in neighbors[node]:
                if neighbor not in labels:
                    labels[neighbor] = label
                    stack.append(neighbor)
        components.append(sorted(component))
    anchors = set(anchor_ids) & set(nodes)
    # A calibration path must reach at least one fixed human Anchor.
    anchored_components = {labels[node] for node in anchors}
    return {
        "node_count": len(nodes),
        "edge_count": sum(map(len, neighbors.values())) // 2,
        "component_count": len(components),
        "is_connected": bool(nodes) and len(components) == 1,
        "components": components,
        "component_labels": labels,
        "isolated_samples": [node for node in nodes if not neighbors[node]],
        "comparison_counts": counts,
        "unique_opponent_counts": {node: len(neighbors[node]) for node in nodes},
        "min_comparisons": min(counts.values(), default=0),
        "candidates_without_anchor_path": [node for node in nodes if node not in anchors and labels[node] not in anchored_components],
    }
