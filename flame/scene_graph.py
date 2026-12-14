"""The observed semantic scene graph G_t = (V_t, E_t).

This is the only structural representation the model ever sees. It is built
incrementally from the agent's own observations, so it is partial by
construction: rooms appear as they are observed, objects only after they have
been seen often enough to become persistent, and sources are hypotheses read off
the field belief rather than annotations.

It deliberately carries no material labels, no propagation parameters and no
simulator identifiers. Anything an embodied agent could not measure is absent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

Point = Tuple[float, float]

RELATIONS = ("adjacency", "containment", "proximity", "connectivity")
NODE_KINDS = ("room", "object", "source")


@dataclass
class GraphNode:
    node_id: str
    kind: str
    label: str
    centroid: Point
    extent: Tuple[float, float]
    observations: int = 0
    confidence: float = 1.0
    provisional: bool = False
    attributes: Dict[str, Any] = field(default_factory=dict)

    @property
    def support(self) -> Tuple[float, float, float, float]:
        (cx, cy), (w, h) = self.centroid, self.extent
        return (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)

    @property
    def area(self) -> float:
        return self.extent[0] * self.extent[1]


@dataclass
class GraphEdge:
    source: str
    target: str
    relation: str

    def __post_init__(self) -> None:
        if self.relation not in RELATIONS:
            raise ValueError(f"unknown relation {self.relation!r}")


@dataclass
class SceneGraph:
    nodes: Dict[str, GraphNode] = field(default_factory=dict)
    edges: List[GraphEdge] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.nodes)

    def add_node(self, node: GraphNode) -> None:
        self.nodes[node.node_id] = node

    def add_edge(self, source: str, target: str, relation: str) -> None:
        if source == target or source not in self.nodes or target not in self.nodes:
            return
        for edge in self.edges:
            if edge.relation == relation and {edge.source, edge.target} == {source, target}:
                return
        self.edges.append(GraphEdge(source=source, target=target, relation=relation))

    def of_kind(self, kind: str) -> List[GraphNode]:
        return [n for n in self.nodes.values() if n.kind == kind]

    @property
    def regions(self) -> List[GraphNode]:
        """Nodes the policy may navigate to. While room boundaries are still
        unknown these are provisional frontier regions, which is what keeps the
        action space non-empty in the cold-start condition."""
        return [n for n in self.nodes.values() if n.kind == "room"]

    def region_ids(self) -> List[str]:
        return sorted(n.node_id for n in self.regions)

    def neighbours(self, node_id: str, relation: Optional[str] = None) -> List[str]:
        out: List[str] = []
        for edge in self.edges:
            if relation is not None and edge.relation != relation:
                continue
            if edge.source == node_id:
                out.append(edge.target)
            elif edge.target == node_id:
                out.append(edge.source)
        return out

    def containing_room(self, node_id: str) -> Optional[str]:
        for room in self.neighbours(node_id, "containment"):
            if self.nodes.get(room) is not None and self.nodes[room].kind == "room":
                return room
        return None

    def to_json(self) -> Dict[str, Any]:
        """Serialisation placed in the prompt (see flame/llm/prompt.py)."""
        return {
            "nodes": [
                {
                    "id": n.node_id,
                    "type": n.kind,
                    "label": n.label,
                    "centroid": [round(n.centroid[0], 2), round(n.centroid[1], 2)],
                    "extent": [round(n.extent[0], 2), round(n.extent[1], 2)],
                    "observations": n.observations,
                    "provisional": n.provisional,
                }
                for n in sorted(self.nodes.values(), key=lambda x: x.node_id)
            ],
            "edges": [
                {"from": e.source, "to": e.target, "relation": e.relation}
                for e in self.edges
            ],
        }

    @staticmethod
    def from_json(data: Dict[str, Any]) -> "SceneGraph":
        graph = SceneGraph()
        for n in data.get("nodes", []):
            graph.add_node(
                GraphNode(
                    node_id=n["id"],
                    kind=n["type"],
                    label=n["label"],
                    centroid=(float(n["centroid"][0]), float(n["centroid"][1])),
                    extent=(float(n["extent"][0]), float(n["extent"][1])),
                    observations=int(n.get("observations", 0)),
                    provisional=bool(n.get("provisional", False)),
                )
            )
        for e in data.get("edges", []):
            graph.add_edge(e["from"], e["to"], e["relation"])
        return graph
