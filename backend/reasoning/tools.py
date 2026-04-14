"""
OpenAI tool definitions and dispatcher for the ReflexityAI reasoning engine.

Tools allow the model to:
- Extract entities from user queries
- Traverse the knowledge graph
- Look up financial data
- Retrieve geopolitical signals
- Find causal chains between entities
"""

import json
import os

from graph.knowledge_graph import KnowledgeGraph
from signals.feed import SignalFeed


# ------------------------------------------------------------------ #
#  Tool schemas (OpenAI function-calling format)                       #
# ------------------------------------------------------------------ #

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "extract_entities",
            "description": (
                "Extract financial entities (companies, countries, commodities, "
                "shipping routes, sectors) from the query text. Returns matched "
                "node IDs from the knowledge graph."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query_text": {
                        "type": "string",
                        "description": "The user query to extract entities from"
                    }
                },
                "required": ["query_text"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_graph_neighbors",
            "description": (
                "Get all nodes connected to a given node within N hops in "
                "the knowledge graph. Useful for finding what is affected by "
                "a disruption."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "node_id": {
                        "type": "string",
                        "description": "The node ID to explore from"
                    },
                    "depth": {
                        "type": "integer",
                        "description": "Number of hops (1-3, default 2)",
                        "default": 2
                    }
                },
                "required": ["node_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_causal_path",
            "description": (
                "Find the shortest causal path between two entities in the "
                "knowledge graph. Reveals how event A propagates to affect entity B."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "description": "Source node ID (e.g., 'iran')"
                    },
                    "target": {
                        "type": "string",
                        "description": "Target node ID (e.g., 'xom')"
                    }
                },
                "required": ["source", "target"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_financial_data",
            "description": (
                "Look up current financial data for a commodity, ETF, index, "
                "or individual stock. Returns price, change, and metadata."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "asset_id": {
                        "type": "string",
                        "description": (
                            "Asset identifier. Examples: 'crude_oil', 'XLE', "
                            "'sp500', 'XOM', 'NVDA', 'strait_of_hormuz_flow_mbpd'"
                        )
                    }
                },
                "required": ["asset_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_active_signals",
            "description": (
                "Retrieve active geopolitical and macro signals. Can filter "
                "by category (geopolitical, macro, logistics) or severity "
                "(low, medium, high, critical)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Filter by category (optional)",
                        "enum": ["geopolitical", "macro", "logistics"]
                    },
                    "severity": {
                        "type": "string",
                        "description": "Filter by severity (optional)",
                        "enum": ["low", "medium", "high", "critical"]
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "find_nodes_by_type",
            "description": (
                "List all knowledge graph nodes of a given type. "
                "Useful for discovering what companies, countries, or "
                "commodities are tracked."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "node_type": {
                        "type": "string",
                        "description": "Node type to list",
                        "enum": ["company", "country", "commodity", "route", "sector"]
                    }
                },
                "required": ["node_type"]
            }
        }
    },
]


# ------------------------------------------------------------------ #
#  Tool dispatcher                                                     #
# ------------------------------------------------------------------ #

class ToolDispatcher:
    def __init__(self, knowledge_graph: KnowledgeGraph, signal_feed: SignalFeed):
        self.kg = knowledge_graph
        self.sf = signal_feed
        self._financial_data = self._load_financial_data()

    def _load_financial_data(self) -> dict:
        data_path = os.path.join(
            os.path.dirname(__file__), "..", "data", "financial.json"
        )
        with open(data_path, "r") as f:
            return json.load(f)

    def dispatch(self, tool_name: str, arguments_json: str) -> dict:
        args = json.loads(arguments_json) if isinstance(arguments_json, str) else arguments_json
        handlers = {
            "extract_entities": self._extract_entities,
            "get_graph_neighbors": self._get_graph_neighbors,
            "get_causal_path": self._get_causal_path,
            "get_financial_data": self._get_financial_data,
            "get_active_signals": self._get_active_signals,
            "find_nodes_by_type": self._find_nodes_by_type,
        }
        handler = handlers.get(tool_name)
        if not handler:
            return {"error": f"Unknown tool: {tool_name}"}
        return handler(**args)

    def _extract_entities(self, query_text: str) -> dict:
        """Fuzzy-match entities in the query against knowledge graph node labels."""
        found = []
        query_lower = query_text.lower()

        # Direct label matching
        for node_id, data in self.kg.G.nodes(data=True):
            label = data.get("label", "").lower()
            # Check node label or common aliases
            aliases = [label, node_id.replace("_", " ")]
            if any(alias in query_lower for alias in aliases):
                found.append({
                    "node_id": node_id,
                    "label": data.get("label"),
                    "type": data.get("type"),
                })

        return {
            "entities_found": found,
            "count": len(found),
            "note": (
                "Matched against knowledge graph labels. "
                "Use node_ids for graph traversal tools."
            )
        }

    def _get_graph_neighbors(self, node_id: str, depth: int = 2) -> dict:
        neighbors = self.kg.get_neighbors(node_id, depth=min(depth, 3))
        node_data = self.kg.get_node_data(node_id)
        enriched = []
        for n in neighbors:
            d = self.kg.get_node_data(n)
            edge_data = self.kg.get_edge_data(node_id, n)
            enriched.append({
                "node_id": n,
                "label": d.get("label"),
                "type": d.get("type"),
                "relationship": edge_data.get("relationship"),
                "weight": edge_data.get("weight"),
            })
        return {
            "source_node": {"node_id": node_id, **node_data},
            "neighbors": enriched,
            "count": len(enriched),
        }

    def _get_causal_path(self, source: str, target: str) -> dict:
        path = self.kg.get_causal_path(source, target)
        if not path:
            return {
                "path_found": False,
                "source": source,
                "target": target,
                "message": "No direct causal path found in knowledge graph",
            }
        path_details = []
        for i, node_id in enumerate(path):
            d = self.kg.get_node_data(node_id)
            edge_data = {}
            if i < len(path) - 1:
                edge_data = self.kg.get_edge_data(node_id, path[i + 1])
            path_details.append({
                "node_id": node_id,
                "label": d.get("label"),
                "type": d.get("type"),
                "next_relationship": edge_data.get("relationship"),
                "next_weight": edge_data.get("weight"),
            })
        return {
            "path_found": True,
            "path_length": len(path),
            "path": path_details,
        }

    def _get_financial_data(self, asset_id: str) -> dict:
        fd = self._financial_data
        asset_lower = asset_id.lower()

        # Search across all categories
        for category in ["commodities", "equity_indices", "sector_etfs", "individual_stocks", "macro_indicators"]:
            data = fd.get(category, {})
            if asset_id in data:
                return {"category": category, "asset_id": asset_id, "data": data[asset_id]}
            # Case-insensitive search
            for key, val in data.items():
                if key.lower() == asset_lower:
                    return {"category": category, "asset_id": key, "data": val}
                if isinstance(val, dict):
                    ticker = val.get("ticker", "")
                    name = val.get("name", "").lower()
                    if ticker and ticker.upper() == asset_id.upper():
                        return {"category": category, "asset_id": key, "data": val}
                    if asset_lower in name:
                        return {"category": category, "asset_id": key, "data": val}

        return {
            "error": f"Asset '{asset_id}' not found in financial data",
            "available_categories": list(fd.keys()),
        }

    def _get_active_signals(self, category: str = None, severity: str = None) -> dict:
        if category:
            sigs = self.sf.get_by_category(category)
        elif severity:
            sigs = self.sf.get_by_severity(severity)
        else:
            sigs = self.sf.get_signals().signals

        return {
            "signals": [s.model_dump() for s in sigs],
            "count": len(sigs),
            "filter_applied": {"category": category, "severity": severity},
        }

    def _find_nodes_by_type(self, node_type: str) -> dict:
        node_ids = self.kg.find_nodes_by_type(node_type)
        nodes = [
            {
                "node_id": n,
                "label": self.kg.get_node_data(n).get("label"),
                **{k: v for k, v in self.kg.get_node_data(n).items()
                   if k not in ("label", "type")},
            }
            for n in node_ids
        ]
        return {"node_type": node_type, "nodes": nodes, "count": len(nodes)}
