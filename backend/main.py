from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from reasoning.engine import ReasoningEngine
from signals.feed import SignalFeed
from graph.knowledge_graph import KnowledgeGraph
from models import QueryRequest, QueryResponse, SignalsResponse, GraphResponse

app = FastAPI(
    title="ReflexityAI API",
    description="AI-powered financial reasoning engine with geopolitical signal integration",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Singletons initialized at startup
reasoning_engine: ReasoningEngine
signal_feed: SignalFeed
knowledge_graph: KnowledgeGraph


@app.on_event("startup")
async def startup():
    global reasoning_engine, signal_feed, knowledge_graph
    knowledge_graph = KnowledgeGraph()
    knowledge_graph.build()
    signal_feed = SignalFeed()
    reasoning_engine = ReasoningEngine(knowledge_graph=knowledge_graph)


@app.get("/health")
async def health():
    return {"status": "ok", "service": "ReflexityAI"}


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Main reasoning endpoint. Takes a natural-language financial query
    and returns structured reasoning steps, scenarios, and confidence scores.
    """
    result = await reasoning_engine.reason(request.query, request.context)
    return result


@app.get("/signals", response_model=SignalsResponse)
async def signals():
    """
    Returns current mock geopolitical and macro signals.
    """
    return signal_feed.get_signals()


@app.get("/graph", response_model=GraphResponse)
async def graph():
    """
    Returns knowledge graph nodes and edges for visualization.
    """
    return knowledge_graph.to_dict()
