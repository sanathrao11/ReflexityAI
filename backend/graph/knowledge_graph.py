"""
Knowledge Graph for ReflexityAI.

Nodes: companies, countries, commodities, shipping routes, sectors
Edges: supply chain relationships, geopolitical dependencies, trade flows

Built with networkx (in-memory). The graph is traversed by the reasoning
engine to discover causal chains when a user poses a scenario query.
"""

import networkx as nx
from models import GraphNode, GraphEdge, GraphResponse


# Node type constants
TYPE_COMPANY = "company"
TYPE_COUNTRY = "country"
TYPE_COMMODITY = "commodity"
TYPE_ROUTE = "route"
TYPE_SECTOR = "sector"

# Edge relationship constants
REL_PRODUCES = "produces"
REL_CONSUMES = "consumes"
REL_CONTROLS = "controls"
REL_DEPENDS_ON = "depends_on"
REL_TRANSITS_VIA = "transits_via"
REL_PART_OF = "part_of"
REL_COMPETES_WITH = "competes_with"
REL_SUPPLIES_TO = "supplies_to"
REL_EXPOSED_TO = "exposed_to"


class KnowledgeGraph:
    def __init__(self):
        self.G = nx.DiGraph()

    def build(self):
        """Populate the graph with financial and geopolitical domain knowledge."""
        self._add_commodities()
        self._add_countries()
        self._add_routes()
        self._add_sectors()
        self._add_companies()
        self._add_relationships()

    # ------------------------------------------------------------------ #
    #  Node population                                                     #
    # ------------------------------------------------------------------ #

    def _add_commodities(self):
        commodities = [
            ("crude_oil", "Crude Oil", {"unit": "barrel", "ticker": "CL=F"}),
            ("natural_gas", "Natural Gas", {"unit": "MMBtu", "ticker": "NG=F"}),
            ("lng", "LNG", {"unit": "MMBtu", "ticker": None}),
            ("semiconductors", "Semiconductors", {"unit": "units", "ticker": "SOXX"}),
            ("wheat", "Wheat", {"unit": "bushel", "ticker": "ZW=F"}),
            ("copper", "Copper", {"unit": "ton", "ticker": "HG=F"}),
            ("lithium", "Lithium", {"unit": "ton", "ticker": "LTHM"}),
            ("rare_earths", "Rare Earth Elements", {"unit": "ton", "ticker": None}),
        ]
        for node_id, label, props in commodities:
            self.G.add_node(node_id, label=label, type=TYPE_COMMODITY, **props)

    def _add_countries(self):
        countries = [
            ("usa", "United States", {"gdp_rank": 1, "region": "North America"}),
            ("china", "China", {"gdp_rank": 2, "region": "Asia"}),
            ("russia", "Russia", {"gdp_rank": 11, "region": "Eurasia"}),
            ("saudi_arabia", "Saudi Arabia", {"gdp_rank": 18, "region": "Middle East"}),
            ("iran", "Iran", {"gdp_rank": 19, "region": "Middle East"}),
            ("taiwan", "Taiwan", {"gdp_rank": 21, "region": "Asia"}),
            ("germany", "Germany", {"gdp_rank": 4, "region": "Europe"}),
            ("japan", "Japan", {"gdp_rank": 3, "region": "Asia"}),
            ("south_korea", "South Korea", {"gdp_rank": 13, "region": "Asia"}),
            ("uae", "UAE", {"gdp_rank": 29, "region": "Middle East"}),
            ("qatar", "Qatar", {"gdp_rank": 52, "region": "Middle East"}),
            ("ukraine", "Ukraine", {"gdp_rank": 56, "region": "Europe"}),
            ("india", "India", {"gdp_rank": 5, "region": "Asia"}),
        ]
        for node_id, label, props in countries:
            self.G.add_node(node_id, label=label, type=TYPE_COUNTRY, **props)

    def _add_routes(self):
        routes = [
            ("strait_of_hormuz", "Strait of Hormuz",
             {"daily_flow_mbpd": 21, "criticality": "critical",
              "description": "~21M barrels/day — 20% of global oil trade"}),
            ("strait_of_malacca", "Strait of Malacca",
             {"daily_flow_mbpd": 16, "criticality": "critical",
              "description": "Key route between Indian Ocean and Pacific"}),
            ("suez_canal", "Suez Canal",
             {"daily_flow_mbpd": 5, "criticality": "high",
              "description": "Connects Red Sea to Mediterranean"}),
            ("panama_canal", "Panama Canal",
             {"daily_flow_mbpd": 1, "criticality": "medium",
              "description": "Atlantic-Pacific shortcut, LNG route"}),
            ("taiwan_strait", "Taiwan Strait",
             {"daily_flow_mbpd": 0, "criticality": "critical",
              "description": "Critical semiconductor trade corridor"}),
            ("bab_el_mandeb", "Bab-el-Mandeb",
             {"daily_flow_mbpd": 6, "criticality": "high",
              "description": "Red Sea entry — impacted by Houthi attacks"}),
        ]
        for node_id, label, props in routes:
            self.G.add_node(node_id, label=label, type=TYPE_ROUTE, **props)

    def _add_sectors(self):
        sectors = [
            ("energy", "Energy", {"etf": "XLE"}),
            ("technology", "Technology", {"etf": "XLK"}),
            ("semiconductors_sector", "Semiconductors", {"etf": "SOXX"}),
            ("defense", "Defense & Aerospace", {"etf": "ITA"}),
            ("agriculture", "Agriculture", {"etf": "MOO"}),
            ("materials", "Materials", {"etf": "XLB"}),
            ("transportation", "Transportation", {"etf": "IYT"}),
            ("utilities", "Utilities", {"etf": "XLU"}),
            ("financials", "Financials", {"etf": "XLF"}),
        ]
        for node_id, label, props in sectors:
            self.G.add_node(node_id, label=label, type=TYPE_SECTOR, **props)

    def _add_companies(self):
        companies = [
            ("exxon", "ExxonMobil", {"ticker": "XOM", "sector": "energy"}),
            ("chevron", "Chevron", {"ticker": "CVX", "sector": "energy"}),
            ("bp", "BP", {"ticker": "BP", "sector": "energy"}),
            ("shell", "Shell", {"ticker": "SHEL", "sector": "energy"}),
            ("tsmc", "TSMC", {"ticker": "TSM", "sector": "semiconductors"}),
            ("nvidia", "NVIDIA", {"ticker": "NVDA", "sector": "semiconductors"}),
            ("intel", "Intel", {"ticker": "INTC", "sector": "semiconductors"}),
            ("samsung", "Samsung Electronics", {"ticker": "005930.KS", "sector": "semiconductors"}),
            ("lockheed", "Lockheed Martin", {"ticker": "LMT", "sector": "defense"}),
            ("raytheon", "RTX", {"ticker": "RTX", "sector": "defense"}),
            ("boeing", "Boeing", {"ticker": "BA", "sector": "defense"}),
            ("caterpillar", "Caterpillar", {"ticker": "CAT", "sector": "materials"}),
            ("maersk", "Maersk", {"ticker": "MAERSK-B.CO", "sector": "transportation"}),
        ]
        for node_id, label, props in companies:
            self.G.add_node(node_id, label=label, type=TYPE_COMPANY, **props)

    def _add_relationships(self):
        edges = [
            # Oil production
            ("saudi_arabia", "crude_oil", REL_PRODUCES, 0.95),
            ("russia", "crude_oil", REL_PRODUCES, 0.85),
            ("usa", "crude_oil", REL_PRODUCES, 0.80),
            ("iran", "crude_oil", REL_PRODUCES, 0.60),
            ("uae", "crude_oil", REL_PRODUCES, 0.70),

            # Gas production
            ("russia", "natural_gas", REL_PRODUCES, 0.90),
            ("qatar", "lng", REL_PRODUCES, 0.85),
            ("usa", "natural_gas", REL_PRODUCES, 0.75),

            # Semiconductor production
            ("taiwan", "semiconductors", REL_PRODUCES, 0.95),
            ("south_korea", "semiconductors", REL_PRODUCES, 0.75),
            ("usa", "semiconductors", REL_PRODUCES, 0.55),

            # Rare earths
            ("china", "rare_earths", REL_PRODUCES, 0.85),

            # Route dependencies
            ("saudi_arabia", "strait_of_hormuz", REL_TRANSITS_VIA, 0.95),
            ("iran", "strait_of_hormuz", REL_CONTROLS, 0.80),
            ("uae", "strait_of_hormuz", REL_TRANSITS_VIA, 0.90),
            ("qatar", "strait_of_hormuz", REL_TRANSITS_VIA, 0.85),
            ("russia", "bab_el_mandeb", REL_TRANSITS_VIA, 0.30),
            ("taiwan", "taiwan_strait", REL_TRANSITS_VIA, 0.90),
            ("china", "taiwan_strait", REL_CONTROLS, 0.70),

            # Company → commodity exposure
            ("exxon", "crude_oil", REL_EXPOSED_TO, 0.90),
            ("chevron", "crude_oil", REL_EXPOSED_TO, 0.85),
            ("bp", "crude_oil", REL_EXPOSED_TO, 0.88),
            ("shell", "crude_oil", REL_EXPOSED_TO, 0.87),
            ("tsmc", "semiconductors", REL_PART_OF, 0.99),
            ("nvidia", "semiconductors", REL_DEPENDS_ON, 0.95),
            ("intel", "semiconductors", REL_PART_OF, 0.85),
            ("samsung", "semiconductors", REL_PART_OF, 0.90),

            # Company → country
            ("exxon", "usa", REL_PART_OF, 0.80),
            ("chevron", "usa", REL_PART_OF, 0.80),
            ("tsmc", "taiwan", REL_PART_OF, 0.95),
            ("samsung", "south_korea", REL_PART_OF, 0.90),

            # Sector → commodity
            ("energy", "crude_oil", REL_DEPENDS_ON, 0.95),
            ("energy", "natural_gas", REL_DEPENDS_ON, 0.80),
            ("semiconductors_sector", "semiconductors", REL_DEPENDS_ON, 0.99),
            ("agriculture", "wheat", REL_DEPENDS_ON, 0.70),
            ("materials", "copper", REL_DEPENDS_ON, 0.75),
            ("materials", "lithium", REL_DEPENDS_ON, 0.60),

            # Country dependencies
            ("germany", "natural_gas", REL_DEPENDS_ON, 0.80),
            ("germany", "russia", REL_DEPENDS_ON, 0.60),
            ("japan", "crude_oil", REL_DEPENDS_ON, 0.90),
            ("japan", "strait_of_hormuz", REL_DEPENDS_ON, 0.85),
            ("india", "crude_oil", REL_DEPENDS_ON, 0.75),
            ("china", "crude_oil", REL_DEPENDS_ON, 0.70),
            ("usa", "semiconductors", REL_DEPENDS_ON, 0.80),
            ("usa", "rare_earths", REL_DEPENDS_ON, 0.65),

            # Ukraine wheat
            ("ukraine", "wheat", REL_PRODUCES, 0.80),
            ("russia", "wheat", REL_PRODUCES, 0.70),
        ]
        for src, tgt, rel, weight in edges:
            self.G.add_edge(src, tgt, relationship=rel, weight=weight)

    # ------------------------------------------------------------------ #
    #  Query methods                                                       #
    # ------------------------------------------------------------------ #

    def get_neighbors(self, node_id: str, depth: int = 2) -> list[str]:
        """Return all nodes reachable within `depth` hops from node_id."""
        if node_id not in self.G:
            return []
        nodes = set()
        frontier = {node_id}
        for _ in range(depth):
            next_frontier = set()
            for n in frontier:
                next_frontier.update(self.G.successors(n))
                next_frontier.update(self.G.predecessors(n))
            frontier = next_frontier - nodes - {node_id}
            nodes.update(frontier)
        return list(nodes)

    def get_causal_path(self, source: str, target: str) -> list[str]:
        """Return the shortest causal path between two nodes."""
        try:
            return nx.shortest_path(self.G, source, target)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []

    def find_nodes_by_type(self, node_type: str) -> list[str]:
        """Return all node IDs of a given type."""
        return [
            n for n, d in self.G.nodes(data=True)
            if d.get("type") == node_type
        ]

    def find_nodes_by_label(self, label_fragment: str) -> list[str]:
        """Case-insensitive partial match on node labels."""
        fragment = label_fragment.lower()
        return [
            n for n, d in self.G.nodes(data=True)
            if fragment in d.get("label", "").lower()
        ]

    def get_node_data(self, node_id: str) -> dict:
        return dict(self.G.nodes.get(node_id, {}))

    def get_edge_data(self, source: str, target: str) -> dict:
        return dict(self.G.edges.get((source, target), {}))

    def get_all_paths_to(self, target: str, node_type_filter: str = None) -> list[list[str]]:
        """Find all paths that end at target, optionally filtering by source node type."""
        paths = []
        sources = self.G.nodes()
        if node_type_filter:
            sources = self.find_nodes_by_type(node_type_filter)
        for src in sources:
            if src == target:
                continue
            try:
                path = nx.shortest_path(self.G, src, target)
                if len(path) > 1:
                    paths.append(path)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                pass
        return paths

    # ------------------------------------------------------------------ #
    #  Serialization                                                       #
    # ------------------------------------------------------------------ #

    def to_dict(self) -> GraphResponse:
        nodes = [
            GraphNode(
                id=n,
                label=d.get("label", n),
                type=d.get("type", "unknown"),
                properties={k: v for k, v in d.items() if k not in ("label", "type")},
            )
            for n, d in self.G.nodes(data=True)
        ]
        edges = [
            GraphEdge(
                source=u,
                target=v,
                relationship=d.get("relationship", "related_to"),
                weight=d.get("weight", 1.0),
            )
            for u, v, d in self.G.edges(data=True)
        ]
        return GraphResponse(
            nodes=nodes,
            edges=edges,
            total_nodes=len(nodes),
            total_edges=len(edges),
        )
