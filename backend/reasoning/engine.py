"""
ReflexityAI Reasoning Engine

Uses OpenAI tool-calling to decompose a financial query into:
  1. Entity extraction  — identify companies, countries, commodities, routes
  2. Graph traversal    — find causal connections in the knowledge graph
  3. Signal enrichment  — attach relevant geopolitical signals
  4. Scenario building  — generate bull / base / bear hypotheses
  5. Confidence scoring — score each step and the overall output

The engine is deliberately conservative: it surfaces uncertainty rather
than filling gaps with confident-sounding hallucinations.
"""

import os
import json
from dotenv import load_dotenv
from openai import AsyncOpenAI

from graph.knowledge_graph import KnowledgeGraph
from signals.feed import SignalFeed
from reasoning.tools import TOOL_DEFINITIONS, ToolDispatcher
from models import (
    QueryResponse, ReasoningStep, Scenario, Source
)

load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")

SYSTEM_PROMPT = """You are ReflexityAI — a financial reasoning engine, not a chatbot.

Your role is to analyse financial and geopolitical queries by:
1. EXTRACTING entities (companies, countries, commodities, shipping routes)
2. TRAVERSING a knowledge graph to find causal chains
3. ENRICHING with real-world geopolitical signals
4. GENERATING scenarios (bull/base/bear) with probability estimates
5. SCORING your confidence honestly — admit uncertainty rather than guessing

RULES:
- Always use the provided tools before drawing conclusions
- Never fabricate financial figures — use the tools to look them up
- Express uncertainty explicitly (e.g., "confidence: 0.45 because...")
- Structure your final answer as a JSON object matching the ReasoningOutput schema
- Cite every claim with its source (graph traversal, signal ID, financial data)
"""

FINAL_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {
            "type": "string",
            "description": "2-3 sentence summary of the reasoning conclusion"
        },
        "confidence": {
            "type": "number",
            "description": "Overall confidence 0.0-1.0"
        },
        "reasoning_steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "step_number": {"type": "integer"},
                    "type": {"type": "string"},
                    "description": {"type": "string"},
                    "entities": {"type": "array", "items": {"type": "string"}},
                    "confidence": {"type": "number"}
                }
            }
        },
        "scenarios": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "probability": {"type": "number"},
                    "impact_score": {"type": "number"},
                    "affected_assets": {"type": "array", "items": {"type": "string"}},
                    "time_horizon": {"type": "string"}
                }
            }
        },
        "sources": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "type": {"type": "string"},
                    "relevance": {"type": "number"}
                }
            }
        }
    }
}


class ReasoningEngine:
    def __init__(self, knowledge_graph: KnowledgeGraph):
        self.kg = knowledge_graph
        self.signal_feed = SignalFeed()
        self.client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.dispatcher = ToolDispatcher(knowledge_graph=self.kg, signal_feed=self.signal_feed)

    async def reason(self, query: str, context: dict = None) -> QueryResponse:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Analyse this financial query using your tools, then return a JSON "
                    f"object matching the ReasoningOutput schema:\n\n{query}"
                    + (f"\n\nAdditional context: {json.dumps(context)}" if context else "")
                )
            }
        ]

        # Agentic loop — model calls tools until it's ready to produce final answer
        for _ in range(8):  # max 8 iterations
            response = await self.client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOL_DEFINITIONS,
                tool_choice="auto",
                temperature=0.2,
            )

            msg = response.choices[0].message

            # No tool calls → extract final JSON answer
            if not msg.tool_calls:
                return self._parse_final_answer(query, msg.content)

            # Append assistant message with tool calls
            messages.append(msg)

            # Execute each tool call and append results
            for tc in msg.tool_calls:
                result = self.dispatcher.dispatch(tc.function.name, tc.function.arguments)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result),
                })

        # Fallback if loop exhausted
        return self._fallback_response(query)

    def _parse_final_answer(self, query: str, content: str) -> QueryResponse:
        """Extract JSON from model output and build QueryResponse."""
        # Try to find a JSON block in the response
        raw = content.strip()
        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0].strip()
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0].strip()

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Model didn't return valid JSON — build a minimal response
            return QueryResponse(
                query=query,
                summary=content[:500] if content else "Unable to parse reasoning output.",
                confidence=0.3,
                reasoning_steps=[
                    ReasoningStep(
                        step_number=1,
                        type="analysis",
                        description=content[:800] if content else "No analysis available.",
                        confidence=0.3,
                    )
                ],
                scenarios=[],
                sources=[Source(title="AI Model", type="model", relevance=1.0)],
            )

        steps = [
            ReasoningStep(**s) for s in data.get("reasoning_steps", [])
        ]
        scenarios = [
            Scenario(**s) for s in data.get("scenarios", [])
        ]
        sources = [
            Source(**s) for s in data.get("sources", [])
        ]

        return QueryResponse(
            query=query,
            summary=data.get("summary", ""),
            confidence=data.get("confidence", 0.5),
            reasoning_steps=steps,
            scenarios=scenarios,
            sources=sources,
        )

    def _fallback_response(self, query: str) -> QueryResponse:
        return QueryResponse(
            query=query,
            summary=(
                "The reasoning engine reached its iteration limit without producing "
                "a final answer. This may indicate an unusually complex query. "
                "Please try rephrasing or narrowing the question."
            ),
            confidence=0.0,
            reasoning_steps=[],
            scenarios=[],
            sources=[],
        )
