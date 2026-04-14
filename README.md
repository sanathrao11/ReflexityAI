# ReflexityAI

> AI-powered financial reasoning system with geopolitical signal integration

Built for MLH Hackathon — inspired by [Reflexivity](https://reflexivity.com)

---

## What It Is

ReflexityAI is **not a chatbot** — it's a financial reasoning engine. It integrates:

- Real-time financial data signals
- Geopolitical event tracking
- Supply chain disruption analysis
- Causal chain reasoning via structured AI

Every output includes **confidence scores**, **cited sources**, and **auditable reasoning steps**.

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                    FRONTEND (Next.js)                │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────┐  │
│  │ Query Input │  │ Reasoning    │  │ Scenario   │  │
│  │ (NL)        │  │ Steps Panel  │  │ Simulation │  │
│  └─────────────┘  └──────────────┘  └────────────┘  │
└────────────────────────┬────────────────────────────┘
                         │ REST API
┌────────────────────────▼────────────────────────────┐
│                  BACKEND (FastAPI)                   │
│  ┌──────────┐  ┌────────────┐  ┌──────────────────┐ │
│  │ /query   │  │ /signals   │  │ /graph           │ │
│  └──────────┘  └────────────┘  └──────────────────┘ │
│                                                      │
│  ┌─────────────────────────────────────────────────┐ │
│  │           AI REASONING ENGINE (OpenAI)          │ │
│  │  Entity Extraction → Causal Chain → Hypotheses  │ │
│  │  + Confidence Scoring + Source Citation         │ │
│  └─────────────────────────────────────────────────┘ │
│                                                      │
│  ┌─────────────────────────────────────────────────┐ │
│  │              KNOWLEDGE GRAPH (networkx)         │ │
│  │  Companies ↔ Countries ↔ Commodities ↔ Routes  │ │
│  └─────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────┘
```

---

## Tech Stack

| Layer     | Technology              |
|-----------|-------------------------|
| Frontend  | Next.js + Tailwind CSS  |
| Backend   | Python FastAPI          |
| AI        | OpenAI GPT-4o           |
| Graph     | networkx (in-memory)    |
| Data      | Mock JSON files         |

---

## Getting Started

### Prerequisites

- Node.js 18+
- Python 3.10+
- OpenAI API key

### Backend Setup

```bash
cd backend
pip install -r requirements.txt
cp .env.example .env
# Add your OPENAI_API_KEY to .env
uvicorn main:app --reload --port 8000
```

### Frontend Setup

```bash
cd frontend
npm install
cp .env.local.example .env.local
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) to view the app.

---

## Key Features

### Reasoning Engine
- Breaks queries into: entity extraction → causal chains → scenario hypotheses
- Structured output with confidence scoring (0–100%)
- Admits uncertainty rather than hallucinating

### Geopolitical Signals
- Strait of Hormuz disruption scenarios
- Taiwan semiconductor tensions
- Russia-Ukraine energy dependency
- Panama Canal logistics disruptions

### Knowledge Graph
- 50+ nodes: companies, countries, commodities, shipping routes, sectors
- Weighted edges representing supply chain dependencies
- Graph traversal for causal chain discovery

### Scenario Analysis
- Bull / Bear / Base case outputs
- Impact scores per asset class
- Time horizon reasoning (30d / 90d / 1yr)

---

## Example Queries

- *"How would a Strait of Hormuz closure affect US oil majors?"*
- *"What's the second-order impact of Taiwan tensions on semiconductor ETFs?"*
- *"Model a scenario where oil hits $150 — which sectors benefit?"*

---

## Project Structure

```
ReflexityAI/
├── backend/
│   ├── main.py              # FastAPI app entry point
│   ├── reasoning/           # AI reasoning engine
│   ├── graph/               # Knowledge graph module
│   ├── data/                # Mock financial + signals data
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── app/             # Next.js app router
│   │   └── components/      # UI components
│   └── package.json
└── README.md
```

---

## Team

Built with ❤️ for MLH Hackathon 2025
