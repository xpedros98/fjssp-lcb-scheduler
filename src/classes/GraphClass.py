import networkx as nx
import collections

class GraphClass:
    def __init__(self, name, G=nx.DiGraph(), LST_lists=[], pos={}, freqs=collections.defaultdict(int)):
        self.name = name
        self.graph = G
        self.LST_lists = LST_lists
        self.pos = pos
        self.freqs = freqs