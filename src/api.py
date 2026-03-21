"""
API REST FastAPI para Agentic RAG.

Endpoints:
- POST /chat: Chat com RAG agent
- GET /health: Health check
"""

import logging
from typing import Optional
from datetime import datetime
import time

from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
import uvicorn

from .config import settings, validate_settings
from .database import get_database
from .agents import get_rag_graph, EstadoRAG
from .agents.exceptions import AgentException

logger = logging.getLogger(__name__)

# ── Modelos Pydantic ──────────────────────────────────────────

class ChatRequest(BaseModel):
    """Requisição de chat."""
    query: str = Field(..., description="Pergunta do usuário")
    timeout: int = Field(default=60, description="Timeout em segundos")


class Fonte(BaseModel):
    """Fonte de informação."""
    documento: str
    pagina: int
    score_combinado: float


class Verificacao(BaseModel):
    """Resultado da verificação."""
    aprovada: bool
    razao: str
    confianca: float
    problemas: list[str] = []


class ChatResponse(BaseModel):
    """Resposta de chat."""
    resposta_gerada: str = Field(..., description="Resposta do RAG agent")
    verificacao: Verificacao = Field(..., description="Verificação de qualidade")
    fontes: list[Fonte] = Field(..., description="Fontes citadas")
    tentativas: int = Field(..., description="Número de tentativas de geração")
    tempo_execucao: float = Field(..., description="Tempo em segundos")
    estado_final: dict = Field(..., description="Estado final do grafo")


class HealthResponse(BaseModel):
    """Resposta de health check."""
    status: str
    qdrant_online: bool
    documentos_indexados: int
    timestamp: str


# ── Aplicação FastAPI ────────────────────────────────────────

app = FastAPI(
    title="Agentic RAG API",
    description="API REST para chat com RAG agent",
    version="0.1.0",
)


@app.on_event("startup")
async def startup_event():
    """Validações ao iniciar."""
    logger.info("🚀 Iniciando API Agentic RAG...")
    
    try:
        validate_settings()
        
        # Verificar Qdrant
        db = get_database()
        if not db.healthcheck():
            logger.warning("⚠️  Qdrant não está respondendo")
        else:
            logger.info("✓ Qdrant conectado")
        
        # Compilar grafo
        rag_graph = get_rag_graph()
        logger.info("✓ LangGraph compilado")
        
    except Exception as e:
        logger.error(f"❌ Erro ao iniciar: {e}")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check da API."""
    try:
        db = get_database()
        is_online = db.healthcheck()
        
        info = db.get_collection_info() if is_online else {}
        documentos = info.get("points_count", 0) if info else 0
        
        return HealthResponse(
            status="online" if is_online else "degraded",
            qdrant_online=is_online,
            documentos_indexados=documentos,
            timestamp=datetime.now().isoformat(),
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail="Service unavailable")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat endpoint com RAG agent.
    
    Args:
        request: ChatRequest com query
        
    Returns:
        ChatResponse com resposta, verificação, e fontes
    """
    logger.info(f"💬 Chat request: {request.query[:60]}...")
    
    tempo_inicio = time.time()
    
    try:
        # Validar Qdrant
        db = get_database()
        if not db.healthcheck():
            logger.error("Qdrant offline")
            raise HTTPException(
                status_code=503,
                detail="Vector database offline"
            )
        
        # Validar documentos
        info = db.get_collection_info()
        if not info or info.get("points_count", 0) == 0:
            raise HTTPException(
                status_code=400,
                detail="No documents indexed. Run 'python -m src.main index' first."
            )
        
        # Obter grafo
        rag_graph = get_rag_graph()
        
        # Executar grafo
        logger.debug("Executando grafo...")
        estado_final = None
        
        for evento in rag_graph.stream(
            {"pergunta_original": request.query},
            stream_mode="updates",
        ):
            estado_final = evento
        
        # Extrair resultado
        if estado_final:
            estado = list(estado_final.values())[-1] if estado_final else {}
        else:
            estado = {}
        
        # Montar resposta
        resposta_gerada = estado.get("resposta_gerada", "")
        verificacao_dict = estado.get("verificacao", {})
        fontes_dict = estado.get("fontes", [])
        tentativas = estado.get("tentativas", 0)
        
        # Converter para Pydantic models
        verificacao = Verificacao(
            aprovada=verificacao_dict.get("aprovada", False),
            razao=verificacao_dict.get("razao", ""),
            confianca=verificacao_dict.get("confianca", 0.0),
            problemas=verificacao_dict.get("problemas", []),
        )
        
        fontes = [
            Fonte(
                documento=f.get("documento", "desconhecido"),
                pagina=f.get("pagina", 0),
                score_combinado=f.get("score_combinado", 0.0),
            )
            for f in fontes_dict
        ]
        
        tempo_execucao = time.time() - tempo_inicio
        
        logger.info(f"✓ Chat processado em {tempo_execucao:.2f}s")
        
        return ChatResponse(
            resposta_gerada=resposta_gerada,
            verificacao=verificacao,
            fontes=fontes,
            tentativas=tentativas,
            tempo_execucao=tempo_execucao,
            estado_final=estado,
        )
        
    except HTTPException:
        raise
    except AgentException as e:
        logger.error(f"Agent error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")


# ── Main para desenvolvimento ────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
    )
