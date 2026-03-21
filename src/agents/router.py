"""
Funções de roteamento condicional para o grafo LangGraph.

Determinam o nó seguinte baseado no estado atual.
"""

import logging
from typing import Literal
from .state import EstadoRAG
from ..config import settings

logger = logging.getLogger(__name__)


def route_after_judge(state: EstadoRAG) -> Literal["retriever", "rejection", "direct_answer"]:
    """
    Roteamento após nó judge.
    
    Decide qual nó seguinte baseado na decisão do judge:
    - "buscar" → retriever (busca + reranking + geração)
    - "rejeitar" → rejection (rejeita pergunta)
    - "direto" → direct_answer (retorna resposta direta)
    
    Args:
        state: EstadoRAG
        
    Returns:
        Nome do nó seguinte
    """
    decisao = state.get("decisao_juiz", "buscar").lower()
    
    if decisao == "buscar":
        logger.debug("📍 Rota: judge → retriever")
        return "retriever"
    elif decisao == "rejeitar":
        logger.debug("📍 Rota: judge → rejection")
        return "rejection"
    else:  # "direto"
        logger.debug("📍 Rota: judge → direct_answer")
        return "direct_answer"


def route_after_verifier(state: EstadoRAG) -> Literal["generator", "__end__"]:
    """
    Roteamento após nó verifier.
    
    Decide se respo sta foi aprovada:
    - Aprovada OU atingiu max retries → END
    - Rejeitada E tentativas < max → retry generator
    
    Args:
        state: EstadoRAG
        
    Returns:
        Nome do próximo nó ou END
    """
    verificacao = state.get("verificacao", {})
    tentativas = state.get("tentativas", 0)
    max_retries = settings.MAX_RETRIES

    aprovada = verificacao.get("aprovada", False)
    
    if aprovada:
        logger.debug("📍 Rota: verifier → END (aprovada)")
        return "__end__"
    elif tentativas >= max_retries:
        logger.debug(
            f"📍 Rota: verifier → END (max retries {max_retries} atingido)"
        )
        return "__end__"
    else:
        logger.debug(f"📍 Rota: verifier → generator (retry {tentativas + 1})")
        return "generator"
