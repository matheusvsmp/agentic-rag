"""
Compilação do grafo LangGraph para agentic-RAG.

Monta a StateGraph completa com todos os nós e arestas.
"""

import logging
from langgraph.graph import StateGraph, END

from .state import EstadoRAG
from .nodes import (
    judge_node,
    retriever_node,
    reranker_node,
    generator_node,
    verifier_node,
    rejection_node,
    direct_answer_node,
)
from .router import route_after_judge, route_after_verifier

logger = logging.getLogger(__name__)


def build_rag_graph():
    """
    Constrói e compila o grafo LangGraph completo.
    
    Estrutura:
    - START → judge (entry_point)
    - judge → (condicional) → {retriever | rejection | direct_answer}
    - retriever → reranker → generator → verifier
    - verifier → (condicional) → {generator (retry) | END}
    - rejection → END
    - direct_answer → END
    
    Returns:
        Grafo compilado pronto para invocar
    """
    logger.info("🏗️  Compilando LangGraph RAG...")
    
    # Criar StateGraph
    grafo = StateGraph(EstadoRAG)
    
    # ── 1. Registrar todos os nós ──────────────────────────────
    logger.debug("  • Registrando nós...")
    
    grafo.add_node("judge", judge_node)
    grafo.add_node("retriever", retriever_node)
    grafo.add_node("reranker", reranker_node)
    grafo.add_node("generator", generator_node)
    grafo.add_node("verifier", verifier_node)
    grafo.add_node("rejection", rejection_node)
    grafo.add_node("direct_answer", direct_answer_node)
    
    # ── 2. Definir entry point ─────────────────────────────────
    logger.debug("  • Definindo entry point...")
    grafo.set_entry_point("judge")
    
    # ── 3. Arestas condicionais (roteamento) ───────────────────
    logger.debug("  • Adicionando arestas condicionais...")
    
    # Após judge: decide qual caminho tomar
    grafo.add_conditional_edges(
        "judge",
        route_after_judge,
        {
            "retriever": "retriever",
            "rejection": "rejection",
            "direct_answer": "direct_answer",
        }
    )
    
    # Após verifier: aprova ou retry
    grafo.add_conditional_edges(
        "verifier",
        route_after_verifier,
        {
            "generator": "generator",
            "__end__": END,
        }
    )
    
    # ── 4. Arestas lineares ────────────────────────────────────
    logger.debug("  • Adicionando arestas lineares...")
    
    # Fluxo principal: retriever → reranker → generator → verifier
    grafo.add_edge("retriever", "reranker")
    grafo.add_edge("reranker", "generator")
    grafo.add_edge("generator", "verifier")
    
    # Fins alternativos
    grafo.add_edge("rejection", END)
    grafo.add_edge("direct_answer", END)
    
    # ── 5. Compilar grafo ──────────────────────────────────────
    logger.debug("  • Compilando...")
    app = grafo.compile()
    
    logger.info("✅ LangGraph compilado com sucesso!")
    
    return app


# Singleton global
_rag_graph = None


def get_rag_graph():
    """
    Retorna instância global do grafo (lazy initialization).
    
    Returns:
        Grafo compilado
    """
    global _rag_graph
    if _rag_graph is None:
        _rag_graph = build_rag_graph()
    return _rag_graph
