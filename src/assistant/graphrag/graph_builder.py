"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

import networkx as nx

from assistant.infra.schemas import Entity, ExtractionResult


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединить факты, посчитать разные чанки и разрешить встречные замены."""
    graph = nx.DiGraph(conflicts=0)

    def add_entity(entity: Entity, chunk_id: str) -> None:
        if entity.node_id not in graph:
            graph.add_node(entity.node_id, type=entity.type, name=entity.name, sources=[])
        sources = graph.nodes[entity.node_id]["sources"]
        if chunk_id not in sources:
            sources.append(chunk_id)

    for result in results:
        for entity in result.entities:
            add_entity(entity, result.chunk_id)
        for relation in result.relations:
            if not relation.matches_schema():
                continue
            for entity in (relation.subject, relation.object):
                add_entity(entity, result.chunk_id)
            a, b = relation.subject.node_id, relation.object.node_id
            if not graph.has_edge(a, b):
                graph.add_edge(a, b, type=relation.type, weight=0, sources=[])
            edge = graph.edges[a, b]
            if result.chunk_id not in edge["sources"]:
                edge["sources"].append(result.chunk_id)
            edge["weight"] = len(edge["sources"])

    checked = set()
    for a, b, edge in list(graph.edges(data=True)):
        pair = frozenset((a, b))
        if edge["type"] != "REPLACED_BY" or pair in checked or not graph.has_edge(b, a):
            continue
        reverse = graph.edges[b, a]
        if reverse["type"] != "REPLACED_BY":
            continue
        checked.add(pair)
        graph.graph["conflicts"] += 1
        forward_weight, reverse_weight = edge["weight"], reverse["weight"]
        if forward_weight <= reverse_weight:
            graph.remove_edge(a, b)
        if reverse_weight <= forward_weight and graph.has_edge(b, a):
            graph.remove_edge(b, a)
    for _, attrs in graph.nodes(data=True):
        attrs["sources"].sort()
    for _, _, attrs in graph.edges(data=True):
        attrs["sources"].sort()
    return graph

