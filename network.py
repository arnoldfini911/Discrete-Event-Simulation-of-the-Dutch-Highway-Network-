import networkx as nx
import numpy as np
from typing import Optional

class Network:
    graph: nx.Graph

    def __init__(self):
        self.graph = nx.read_gml('network.gml')

    def get_links(self) -> list[tuple[str, str]]:
        return list(self.graph.edges)

    def get_junction_name(self, junction: str) -> str:
        '''
        Returns the name of the given junction.
        '''
        return self.graph.nodes[junction]['name']

    def random_junction(self, exclude: Optional[str] = None):
        '''
        Returns a uniformly chosen random junction from the graph.
        Excludes the given excluded junction if not None.
        '''
        junctions = list(self.graph.nodes)
        if exclude is not None:
            junctions.remove(exclude)

        return np.random.choice(junctions)

    def random_link(self) -> tuple[str, str]:
        edges = list(self.graph.edges)
        return edges[np.random.choice(len(edges))]

    def shortest_path(self, origin: str, destination: str) -> list[str]:
        '''
        Returns the shortest path between the origin and destination.
        The origin and destination are included as the first and last item, respectively.
        '''
        return nx.shortest_path(self.graph, origin, destination)

    def shortest_path_with_incidents(self, origin: str, destination: str, max_speed: float, incidents: list) -> list[str]:
        '''
        Returns the shortest path between the origin and destination, taking account
        with delays by accidents.
        '''
        graph = self.graph.copy()
        
        for incident in incidents:
            edge = (incident.link.start, incident.link.end)
            graph.edges[edge]['length'] = graph.edges[edge]['length'] + (incident.duration * max_speed)

        return nx.shortest_path(graph, origin, destination)

    def junction_distance(self, origin: str, destination: str) -> float:
        '''
        Returns the distance between the two junctions in kilometers.
        '''
        edge = (origin, destination)
        return self.graph.edges[edge]['length'] / 1000

    def get_link_lanes(self, link: tuple[str, str]) -> int:
        return self.graph.edges[link]['lanes']