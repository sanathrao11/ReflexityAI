from pydantic import BaseModel
from typing import Optional


class QueryRequest(BaseModel):
    query: str
    context: Optional[dict] = None


class ReasoningStep(BaseModel):
    step_number: int
    type: str          # "entity_extraction" | "causal_chain" | "hypothesis" | "scenario"
    description: str
    entities: list[str] = []
    confidence: float  # 0.0 – 1.0


class Scenario(BaseModel):
    label: str         # "bull" | "bear" | "base"
    title: str
    description: str
    probability: float
    impact_score: float  # -1.0 to +1.0
    affected_assets: list[str]
    time_horizon: str  # "30d" | "90d" | "1yr"


class Source(BaseModel):
    title: str
    type: str          # "signal" | "graph" | "model"
    relevance: float


class QueryResponse(BaseModel):
    query: str
    summary: str
    confidence: float
    reasoning_steps: list[ReasoningStep]
    scenarios: list[Scenario]
    sources: list[Source]
    disclaimer: str = (
        "This output is AI-generated for informational purposes only. "
        "It is not financial advice. Always consult a licensed financial advisor."
    )


class Signal(BaseModel):
    id: str
    title: str
    category: str      # "geopolitical" | "macro" | "logistics" | "sector"
    severity: str      # "low" | "medium" | "high" | "critical"
    description: str
    affected_regions: list[str]
    affected_assets: list[str]
    timestamp: str


class SignalsResponse(BaseModel):
    signals: list[Signal]
    total: int


class GraphNode(BaseModel):
    id: str
    label: str
    type: str          # "company" | "country" | "commodity" | "route" | "sector"
    properties: dict = {}


class GraphEdge(BaseModel):
    source: str
    target: str
    relationship: str
    weight: float = 1.0


class GraphResponse(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    total_nodes: int
    total_edges: int
