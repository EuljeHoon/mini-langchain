# mini-langchain

A minimal LangChain-like framework built from scratch to understand how LLM application frameworks work internally. Every component — chains, memory, vector stores, tools, agents, and RAG — is implemented in clean, readable Python with no magic.

## What LangChain Does vs. What This Project Implements

LangChain is a massive framework with hundreds of integrations. This project implements the **core architecture** — the foundational patterns that make everything else possible.

| LangChain Feature | What It Does | mini-langchain |
|-------------------|-------------|----------------|
| **LCEL (LangChain Expression Language)** | Pipe operator to chain components | ✅ `A \| B \| C` via `__or__` |
| **PromptTemplate** | Inject variables into prompts | ✅ `PromptTemplate` |
| **LLM Wrappers** | Unified interface for any LLM provider | ✅ `TestChain.invoke()` — swap Gemini/OpenAI/Claude freely |
| **Output Parsers** | Parse LLM text into structured data | ✅ `JsonParser`, `StringParser` |
| **ConversationBufferMemory** | Store recent conversation turns | ✅ `BufferMemory` |
| **ConversationSummaryMemory** | Summarize + retrieve old context | ✅ `HybridMemory` (buffer + vector retrieval) |
| **VectorStore** | Store/search embeddings | ✅ `VectorStore` ABC + InMemory + ChromaDB |
| **RetrievalQA Chain** | RAG pipeline (search docs → generate) | ✅ `RAGChain` |
| **Tools** | Give LLM access to external functions | ✅ `Tool` ABC + Calculator, StringTools |
| **Agents (ReAct)** | LLM decides which tools to use autonomously | ✅ `ReActAgent` |
| **Embeddings** | Text → vector conversion | ✅ `Embedder` ABC + Gemini integration |

### What LangChain Has That This Doesn't (Yet)

- Hundreds of LLM provider integrations (OpenAI, Anthropic, Cohere, etc.)
- Document loaders (PDF, web, database)
- Text splitters (chunk documents for embedding)
- Callbacks and tracing
- Async support
- LangGraph (stateful multi-agent workflows)

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        mini-langchain                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐ │
│  │  Prompt  │ ─→ │   LLM    │ ─→ │  Parser  │ ─→ │  Output  │ │
│  │ Template │    │(any LLM) │    │(JSON/Str)│    │          │ │
│  └──────────┘    └──────────┘    └──────────┘    └──────────┘ │
│       ↑                                                        │
│       │                                                        │
│  ┌────┴─────────────────────────────────────────────────────┐  │
│  │                      Memory Layer                         │  │
│  │  ┌─────────────┐         ┌──────────────────────────┐   │  │
│  │  │BufferMemory │         │     HybridMemory         │   │  │
│  │  │(last N turns)│         │  Buffer + Vector Store   │   │  │
│  │  └─────────────┘         └────────────┬─────────────┘   │  │
│  └───────────────────────────────────────┼──────────────────┘  │
│                                          │                      │
│  ┌───────────────────────────────────────┼──────────────────┐  │
│  │                  Retriever Layer       ▼                  │  │
│  │  ┌─────────────────┐    ┌─────────────────────────────┐ │  │
│  │  │VectorStore (ABC)│←───│InMemoryVectorStore (default)│ │  │
│  │  │                 │←───│ChromaVectorStore  (persist)  │ │  │
│  │  │                 │←───│PineconeVectorStore (cloud)   │ │  │
│  │  └─────────────────┘    └─────────────────────────────┘ │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                     Agent Layer                           │  │
│  │  ┌────────────┐    ┌──────────────────────────────────┐ │  │
│  │  │ ReActAgent │───→│ Tools: Calculator, StringLength, │ │  │
│  │  │(Think-Act) │    │        StringReverse, Custom...  │ │  │
│  │  └────────────┘    └──────────────────────────────────┘ │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Project Structure

```
mini-langchain/
│
├── chains/                    # Execution pipelines
│   ├── base.py                # TestChain — pipe operator (|), base class for all
│   ├── sequential.py          # SequentialChain — runs steps in order
│   ├── conversation.py        # ConversationChain — auto memory load/save
│   └── rag.py                 # RAGChain — document search + LLM generation
│
├── prompts/                   # Prompt construction
│   └── prompt_template.py     # PromptTemplate — variable substitution
│
├── models/                    # LLM and embedding models
│   ├── mock_llm.py            # MockLLM — fake LLM for testing (no API needed)
│   ├── gemini_llm.py          # GeminiLLM — Google Gemini integration
│   ├── embedder.py            # Embedder (ABC) + MockEmbedder (hash-based)
│   └── gemini_embedder.py     # GeminiEmbedder — Gemini embeddings
│
├── parser/                    # Output parsing
│   ├── string_parser.py       # StringParser — passthrough
│   └── json_parser.py         # JsonParser — extracts JSON from LLM output
│
├── memory/                    # Conversation state management
│   ├── buffer.py              # BufferMemory — keeps last N turns
│   └── hybrid.py              # HybridMemory — buffer + vector retrieval
│
├── retrievers/                # Vector storage backends
│   ├── vector_store.py        # VectorStore (ABC) — interface all backends implement
│   ├── in_memory_store.py     # InMemoryVectorStore — numpy cosine similarity
│   └── chroma_store.py        # ChromaVectorStore — persistent local DB
│
├── tools/                     # External capabilities for agents
│   ├── base.py                # Tool (ABC) — name, description, run()
│   ├── calculator.py          # Calculator — math evaluation
│   └── string_tool.py         # StringLength, StringReverse
│
├── agents/                    # Autonomous decision-making
│   └── react_agent.py         # ReActAgent — Thought → Action → Observation loop
│
├── examples/                  # Runnable examples and tests
│   ├── integration_test.py    # 29-assertion automated test suite
│   ├── real_test.py           # Full integration with real Gemini API
│   ├── chain_test.py          # Basic pipeline
│   ├── memory_test.py         # Memory systems
│   ├── conversation_test.py   # Conversation chain
│   ├── agent_test.py          # Agent with tools
│   ├── parser_test.py         # JSON parser
│   └── rag_test.py            # RAG pipeline
│
├── setup.py                   # Package config
├── .env.example               # API key template
└── .gitignore
```

## Data Flow

### Basic Chain

```
{"topic": "RAG"} → PromptTemplate → "Tell me about RAG" → LLM → "RAG is..." → Parser → output
```

### RAG (Retrieval-Augmented Generation)

```
User Question
     │
     ▼
┌─ Embed question ─→ Vector ─→ Search vector store ─→ Top-K documents ─┐
│                                                                        │
└─ Combine: documents + question ─→ PromptTemplate ─→ LLM ─→ Answer ───┘
```

### Agent (ReAct Loop)

```
Question: "Calculate 25 * 4"
     │
     ▼
┌─ LLM decides ─→ "I need calculator" ─→ Action: calculator("25 * 4") ─┐
│                                                                         │
│  Observation: "100"                                                     │
│     │                                                                   │
│     ▼                                                                   │
└─ LLM decides ─→ "I have the answer" ─→ Final Answer: "100" ───────────┘
```

### Hybrid Memory Lifecycle

```
Turn 1-5: stored in buffer (always sent to LLM)
Turn 6+:  oldest turn graduates to vector store
          ↓
Query time: buffer (recent) + vector search (relevant old) → prompt
```

## Getting Started

### Installation

```bash
git clone https://github.com/EuljeHoon/mini-langchain.git
cd mini-langchain
pip install -e ".[all]"
```

### Run Tests (No API Key Needed)

```bash
python examples/integration_test.py
```

All 29 tests run using mock implementations. No internet required.

### Use with Real LLM

1. Get a free Gemini API key from [aistudio.google.com](https://aistudio.google.com)
2. Create `.env`:

```bash
cp .env.example .env
# Add your key to .env
```

3. Run:

```bash
python examples/real_test.py
```

## Extending the Framework

The whole point of this project is that **adding a new LLM, vector store, or tool requires implementing one class with a known interface**. Nothing else changes.

### Add a New LLM Provider

Any class that inherits `TestChain` and implements `invoke(input: str) -> str`:

```python
# models/openai_llm.py
from chains.base import TestChain
from openai import OpenAI

class OpenAILLM(TestChain):
    def __init__(self, model="gpt-4o-mini"):
        self.client = OpenAI()
        self.model = model

    def invoke(self, input):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": input}]
        )
        return response.choices[0].message.content
```

Now use it anywhere:

```python
# Everything works — chains, RAG, agents, conversation
chain = PromptTemplate("...") | OpenAILLM() | StringParser()
rag = RAGChain(embedder=..., vector_store=..., prompt=..., llm=OpenAILLM())
agent = ReActAgent(llm=OpenAILLM(), tools=[...])
```

### Add a New Vector Store Backend

Implement the 3 methods from `VectorStore`:

```python
# retrievers/pinecone_store.py
from retrievers.vector_store import VectorStore

class PineconeVectorStore(VectorStore):
    def insert(self, vector, metadata):
        # store in Pinecone
        pass

    def search(self, query_vector, top_k=3):
        # query Pinecone, return list of {"text": ...}
        pass

    def size(self):
        # return count
        pass
```

### Add a New Tool

Implement `name`, `description`, and `run()`:

```python
# tools/weather.py
from tools.base import Tool

class WeatherTool(Tool):
    name = "weather"
    description = "Get current weather. Input: city name"

    def run(self, input_str):
        # call weather API
        return f"Weather in {input_str}: 25°C, cloudy"
```

### Add a New Embedder

Implement `embed(text) -> list[float]`:

```python
# models/openai_embedder.py
from models.embedder import Embedder
from openai import OpenAI

class OpenAIEmbedder(Embedder):
    def __init__(self):
        self.client = OpenAI()

    def embed(self, text):
        response = self.client.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        return response.data[0].embedding
```

## Design Principles

1. **Readable over clever** — Every file is under 60 lines. No metaclasses, no decorators, no magic.
2. **Interface + Implementation** — Abstract classes define contracts. Swap backends without changing application code.
3. **Pipe operator** — `A | B | C` reads like a data pipeline. Each step transforms input → output.
4. **Batteries included, batteries removable** — Works with MockLLM out of the box. Plug in real services when ready.
5. **Provider agnostic** — The framework doesn't care if you use Gemini, OpenAI, Claude, or a local model. Same interface, different backend.

## Tech Stack

| Component | Default (No Setup) | Production |
|-----------|-------------------|------------|
| LLM | MockLLM | GeminiLLM / OpenAILLM / Any |
| Embedder | MockEmbedder | GeminiEmbedder / OpenAIEmbedder / Any |
| Vector Store | InMemoryVectorStore | ChromaVectorStore / Pinecone / Any |
| Memory | BufferMemory | HybridMemory |

## License

MIT

## Roadmap

Things to implement next:

- [ ] **More LLM providers** — OpenAI, Anthropic Claude, local models (Ollama)
- [ ] **More vector store backends** — Pinecone, FAISS, pgvector
- [ ] **Real embedder options** — OpenAI Embeddings, Sentence Transformers (local)
- [ ] **Document loaders** — Read PDFs, web pages, markdown files into the RAG pipeline
- [ ] **Text splitters** — Chunk large documents before embedding
- [ ] **Streaming responses** — Yield tokens as they arrive instead of waiting for full response
- [ ] **Async support** — Non-blocking LLM calls for concurrent workloads
- [ ] **Callbacks/tracing** — Log each step of chain execution for debugging
- [ ] **Multi-agent workflows** — Multiple agents collaborating (LangGraph-style)
- [ ] **Conversation summary memory** — Use LLM to compress old turns instead of raw storage
