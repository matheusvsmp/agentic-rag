# 🤖 Agentic RAG System — Local LLM + Multi-Stage Agent Pipeline

> Um sistema **Retrieval-Augmented Generation (RAG)** baseado em LangGraph com orquestração de agentes multi-estágios, modelos LLM locais via Ollama, reranking semântico com Cohere, e vector database auto-hospedado com Qdrant.

## 🎯 O Que Este Projeto Faz

Este é um **sistema inteligente de Q&A com feedback quality assurance integrado**. Diferente de RAG simples (retrieve → generate), este sistema:

1. **Analisa a pergunta** com um agente juiz (Mistral) que classifica a intenção da query
2. **Decide estratégia** automaticamente: buscar documentos, rejeitar se fora de escopo, ou responder direto
3. **Recupera documentos** com busca semântica e sub-questões (para perguntas complexas)
4. **Reordena resultados** com API Cohere Rerank (+25-35% melhoria de qualidade)
5. **Gera resposta** com contexto primário via LLaMA 3 8B
6. **Valida resposta** com agente verificador (Mistral 7B) que detecta alucinações
7. **Retenta automaticamente** se a verificação falhar (até 2 tentativas)

**Resultado final:** Respostas com citação de fontes, confiança explícita, e proteção contra alucinações.

---

## 🏗️ Arquitetura

```
┌─────────────────────────────────────────────────────────────────┐
│                        ENTRY: User Query                         │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ▼
           ┌─────────────────────┐
           │   JUDGE NODE        │  (Mistral)
           │  • intent analysis  │  Classifica: retrieval|rejection|direct
           │  • sub-questions    │
           └────────┬────────────┘
                    │
        ┌───────────┼───────────┐
        │           │           │
        ▼           ▼           ▼
    ┌────────┐  ┌────────┐  ┌────────┐
    │RETRIEVER│  │REJECTION│ │DIRECT  │
    │+ RERank │  │ (OOS)   │ │ANSWER  │
    └────┬────┘  └────┬────┘  └───┬────┘
         │            │           │
         ▼            │           │
    ┌──────────┐      │           │
    │ GENERATOR │     │           │
    │ (LLaMA 3) │     │           │
    └────┬─────┘      │           │
         │            │           │
         ▼            │           │
    ┌──────────┐      │           │
    │ VERIFIER │      │           │
    │(Mistral) │      │           │
    └────┬─────┘      │           │
         │ (PASS)     │           │
         └──────┬─────┴───────────┘
                │
                ▼
        ┌─────────────────┐
        │ FINAL RESPONSE  │  JSON: {resposta, verificacao, fontes}
        └─────────────────┘
```

### Estados & Fluxo

**GraphState (Annotated TypedDict):**
```python
class GraphState(TypedDict):
    pergunta: str                    # Query original
    chunks_coletados: Annotated[list, operator.add]  # Acumula resultados
    resposta_gerada: str            # Saída do gerador
    verificacao: dict               # {aprovada, razao, confianca}
    fontes: list[str]              # Chunks citados
    tentativas: Annotated[int, operator.add]  # Contador de retries
```

**Roteamento Condicional:**
- **Judge → Retriever** (intendido=buscar): Inicia pipeline de busca + geração + verificação
- **Judge → Rejection** (intendido=rejeitar): Pergunta fora de escopo, retorna polida recusa
- **Judge → DirectAnswer** (intendido=direto): Pergunta simples, retorna resposta direta sem busca
- **Verifier → Generator** (aprovada=False): Falhou verificação, retenta com feedback (max 2x)
- **Verifier → END** (aprovada=True): Passou verificação, retorna resposta

---

## 📦 Stack Tecnológico Completo

| Camada | Tecnologia | Versão | Justificativa |
|--------|------------|--------|---------------|
| **LLM Orchestration** | LangGraph | ≥0.2.0 | Agentic graph com routing condicional + retry loops nativas; necessário para decisões dinâmicas (judge route) e retry automático (verifier→generator) |
| **Local LLM Inference** | Ollama | ≥0.6.0 | Executa mistral:7b, llama3:8b, mxbai-embed-large localmente; trade-off: latência 3-5s vs privacidade + offline |
| **Vector DB** | Qdrant | ≥1.12.0 | Auto-hospedado via Docker; HNSW indexing <10ms; sem limite de requisições; suporta payload filtering |
| **Semantic Reranking** | Cohere Rerank | ≥5.0.0 | SOTA reranking model (+25-35% melhoria); integração simples via API; free tier 1000 req/mês |
| **Document Parsing** | Docling | ≥2.0.0 | Multi-formato (PDF, DOCX, HTML, TXT); OCR para PDFs scaneados; preserva layout & números de página |
| **LLM Interface** | LangChain | ≥0.1.0 | Abstração sobre Ollama; streaming nativo; integração com Qdrant |
| **REST API** | FastAPI | ≥0.100.0 | Async native; Pydantic validation; OpenAPI auto-gerado; production-ready |
| **HTTP Server** | Uvicorn | ≥0.24.0 | ASGI server com hot-reload; minimal dependencies |
| **Env Management** | python-dotenv | ≥1.0.0 | Carrega COHERE_API_KEY, variáveis de configuração |
| **Type Safety** | Pydantic | ≥2.0.0 | Runtime validation; serialização JSON; IDE autocomplete |
| **PDF Fallback** | PyPDF | ≥3.15.0 | Fallback se Docling falhar; leitura de metadados |

**Dependências Totais:**
```
langchain
langchain-community
langchain-ollama
langgraph
qdrant-client
cohere
python-dotenv
docling
fastapi
uvicorn[standard]
pydantic
pydantic-settings
```

---

## 📂 Estrutura de Diretórios

```
projeto-rag-agent/
├── data/
│   └── documents/              # PDFs, DOCXs, TXTs a indexar
├── src/
│   ├── __init__.py
│   ├── config.py              # Pydantic Settings (env vars)
│   ├── models.py              # Dataclasses: Document, Chunk, Embedding
│   ├── exceptions.py          # Custom exception hierarchy
│   ├── database.py            # QdrantDatabase: CRUD + semantic search
│   ├── embedder.py            # DocumentRegistry, Extractor, Chunker, EmbeddingGenerator
│   ├── embedder_pipeline.py   # Orquestrador: extract → chunk → embed
│   ├── reranker.py            # CoheReranker: API Cohere
│   ├── api.py                 # FastAPI /chat endpoint + /health
│   ├── main.py                # CLI: index|status|chat|docker-up|docker-down
│   │
│   └── agents/
│       ├── __init__.py
│       ├── state.py           # EstadoRAG TypedDict
│       ├── prompts.py         # 4 structured prompts
│       ├── exceptions.py      # AgentException hierarchy
│       ├── llm_wrapper.py     # OllamaClient wrapper
│       ├── retriever.py       # VectorRetriever + sub-questions
│       ├── router.py          # Conditional routing functions
│       ├── graph.py           # StateGraph compilation
│       │
│       └── nodes/             # 7 independent LangGraph nodes
│           ├── judge_node.py          # mistral:7b intent routing
│           ├── retriever_node.py      # VectorRetriever + sub-questions
│           ├── reranker_node.py       # Cohere reranking
│           ├── generator_node.py      # llama3:8b generation
│           ├── verifier_node.py       # hallucination detection + quality check
│           ├── rejection_node.py      # out-of-scope response
│           └── direct_answer_node.py  # simple Q&A (no retrieval)
│
├── debug/
│   ├── test_agents.py         # Unit tests (5 test functions)
│   └── test_graph_e2e.py      # End-to-end tests (3 scenarios)
│
├── docker-compose.yml         # Qdrant local instance
├── requirements.txt           # Python dependencies
├── .env                       # COHERE_API_KEY + config
├── QUICKSTART.md              # Quick setup guide
└── README.md                  # This file
```

---

## 🧠 Modelos LLM & Papéis

| Papel | Modelo | Provider | Latência | Justificativa |
|-------|--------|----------|----------|---------------|
| **Embedding** | mxbai-embed-large | Ollama | ~500ms | 1024-dim vectors; MTEB top-5; suporta cosine distance |
| **Generation** | llama3 | Ollama | 3-4s | 8000-token context; instruction-tuned; ativa e confiável |
| **Judgment** | mistral | Ollama | 2-3s | JSON output nativo; reasoning rápido; ótimo custo/qualidade |
| **Verification** | mistral | Ollama | 2-3s | Modelo dedicado para detecção de alucinações (VERIFIER_MODEL) |

**Todos rodando LOCALMENTE via Ollama** — sem API keys (exceto Cohere Rerank).

---

## 🛠️ Decisões de Arquitetura

### 1. **LangGraph vs. LangChain Simple Chain**
- **Decisão:** LangGraph (agentic state graph)
- **Porquê:** Routing condicional (judge decide retriever|rejection|direct), retry automático (verifier→generator), state accumulation e event streaming nativos
- **Trade-off:** Mais complexo que simple chain, mas produção-ready para workflows adaptativos

### 2. **Cohere Reranking (API) vs. Local Reranking**
- **Decisão:** Cohere API obrigatório
- **Porquê:** SOTA reranking (+25-35% melhoria), free tier 1000 req/mês, simples integração, sem treinamento
- **Trade-off:** API call adicional, latência ~500ms, mas qualidade justifica

### 3. **Docling vs. PyPDF**
- **Decisão:** Docling primário, PyPDF fallback
- **Porquê:** Multi-formato (PDF, DOCX, HTML, TXT), OCR para scanned PDFs, preserva layout & metadata
- **Trade-off:** Docling mais lento na primeira run (~40-100s), mas cache subsequente rápido

### 4. **Ollama Local vs. OpenAI/Claude**
- **Decisão:** Ollama 100% local (mistral:7b, llama3:8b, mxbai-embed-large)
- **Porquê:** Privacidade, offline, sem API limits, customizável
- **Trade-off:** Latência 3-5s vs <1s cloud, modelos menores (~7B) vs frontier models (175B)

### 5. **Qdrant vs. Pinecone/Weaviate**
- **Decisão:** Qdrant local Docker
- **Porquê:** Self-hosted, <10ms search, HNSW indexing, open-source, payload filtering, sem lock-in
- **Trade-off:** Infra overhead vs managed service, mas completo controle

### 6. **Modular Nodes (7 arquivos) vs. Single Monolith**
- **Decisão:** Cada node em arquivo separado (`src/agents/nodes/`)
- **Porquê:** Testabilidade, manutenção, escalabilidade, composição fácil
- **Trade-off:** Mais imports, mas clareza arquitetural ganha

### 7. **Dual Interface (CLI + REST)**
- **Decisão:** `main.py` (CLI) + `api.py` (FastAPI)
- **Porquê:** Development (CLI interativo), production (REST + Swagger docs)
- **Trade-off:** Manutenção dupla, mas cobertura máxima de casos de uso

---

## 🚀 Guia Rápido de Início

### Pré-requisitos
- Python 3.11+
- Poetry ou pip
- Docker + Docker Compose (para Qdrant)
- Ollama 0.6+ com modelos: `mistral`, `llama3`, `mxbai-embed-large`
- Cohere API key (free tier: 1000 req/mês)

### 1. Clone & Setup

```bash
git clone <repo>
cd agentic-rag

# Criar venv
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Instalar dependências
pip install -r requirements.txt
```

### 2. Configurar Variáveis de Ambiente

```bash
# Copiar template
cp .env.example .env

# Editar .env
export COHERE_API_KEY=your_cohere_key_here
export QDRANT_HOST=localhost
export QDRANT_PORT=6333
export OLLAMA_BASE_URL=http://localhost:11434
export GENERATION_MODEL=llama3
export JUDGE_MODEL=mistral
export VERIFIER_MODEL=mistral
```

### 3. Subir Qdrant (Docker)

```bash
docker compose up -d

# Verificar
curl http://localhost:6333/health
# {"title":"QDRANT","version":"v1.12.0","commit":"2345abc"}
```

### 4. Indexar Documentos

```bash
# Colocar arquivos em data/documents/ (PDFs, DOCXs, TXTs)

# Executar indexação
python -m src.main index

# Output esperado:
# ✅ Documento 1/3: report.pdf → 45 chunks
# ✅ Documento 2/3: faq.docx → 12 chunks
# ✅ Documento 3/3: policy.txt → 8 chunks
# 📊 Total: 65 chunks indexados em Qdrant
```

### 5. Usar o Agent

#### Opção A: Chat Interativo (Terminal)

```bash
python -m src.main chat

# Uso:
# > Qual é a política de privacidade?
# 
# 🤖 Agent pensando...
# ✅ Judge: intendido=retrieval, complexidade=2
# 🔍 Retriever: 5 chunks encontrados
# ⚙️ Reranker: top-3 reordenados por relevância
# 📝 Generator: resposta gerada (2 tentativas: 0)
# ✓ Verifier: APROVADA (confiança=0.92)
# 
# Resposta:
# A política de privacidade está em <ref:doc-5> seção 3.1...
# 
# Fontes:
# - doc-5 (pag 10): "Privacy Policy v2.1"
# - doc-5 (pag 12): "Data Retention"
# - doc-1 (pag 3): "User Consent"
# 
# ⏱️ Tempo: 6.2s
```

#### Opção B: REST API

```bash
# Subir servidor
uvicorn src.api:app --reload --port 8000

# Acesso:
# Swagger: http://localhost:8000/docs
# ReDoc: http://localhost:8000/redoc
```

Exemplo request:

```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Qual é a política de privacidade?",
    "top_k": 5,
    "temperature": 0.3
  }'

# Response:
# {
#   "resposta_gerada": "A política de privacidade está em...",
#   "verificacao": {
#     "aprovada": true,
#     "razao": "Resposta factual, bem fundamentada",
#     "confianca": 0.92,
#     "alucinacao_detectada": false
#   },
#   "fontes": [
#     {"chunk_id": "doc-5-p10", "conteudo": "..."},
#     {"chunk_id": "doc-5-p12", "conteudo": "..."}
#   ],
#   "tempo_execucao": 6.2
# }
```

### 6. Testes

```bash
# Testes unitários (sem Qdrant)
python debug/test_agents.py

# Testes end-to-end (requer Qdrant + documents)
python debug/test_graph_e2e.py
```

---

## 📊 Performance & Benchmarks

**Em máquina local (RTX 3080, CPU i7-11700K):**

| Operação | Latência | Notas |
|----------|----------|-------|
| Embedding (mxbai-embed-large) | ~500ms / chunk | Batch: ~50-100ms por chunk |
| Busca Qdrant | ~5-10ms | HNSW indexing |
| Reranking Cohere | ~400-600ms | 5-10 chunks |
| Generation (llama3:8b) | 3-4s | 200-400 tokens |
| Verification (mistral:7b) | 2-3s | JSON output |
| **Total (retrieval path)** | **~7-10s** | Judge + Retriever + Reranker + Generator + Verifier |

**Scaling:**
- Qdrant: Suporta 1M+ vetores em Docker local; crescimento linear de latência
- Cohere: Free tier 1000 req/mês (~33 req/dia); pay-as-you-go após
- Ollama: Latência cresce com modelo size; consider GPU para <100ms

---

## 🔧 Troubleshooting

### ❌ "Ollama not found"
```bash
# Instalar Ollama: https://ollama.com
ollama pull mistral
ollama pull llama3
ollama pull mxbai-embed-large
```

### ❌ "Qdrant connection refused"
```bash
# Verificar Docker
docker compose ps

# Se parado:
docker compose up -d
```

### ❌ "COHERE_API_KEY not set"
```bash
# Adicionar a .env
echo "COHERE_API_KEY=your_key" >> .env
```

### ❌ Resposta com alucinação
- Aumentar `VERIFIER_TEMPERATURE` em `.env` (mais conservador)
- Reranking low relevance chunks: diminuir `top_k` em `retriever.py`
- Melhorar prompt em `src/agents/prompts.py` (PROMPT_VERIFIER)

---

## 📚 Referências

- [LangGraph Documentation](https://python.langchain.com/docs/langgraph)
- [Docling by IBM](https://github.com/IBM/docling)
- [Qdrant Vector Database](https://qdrant.tech/)
- [Cohere Rerank API](https://cohere.com/rerank)
- [Ollama](https://ollama.com/)

---

## 📝 Licença

MIT — Veja [LICENSE](LICENSE)

---

**Built with ❤️ using LangGraph, Ollama, and local-first principles.**