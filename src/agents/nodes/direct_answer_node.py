"""
Nó Direct Answer: Respostas diretas do judge.

Responsabilidades:
- Retornar resposta direta quando judge decide ("direto")
- Pular retriever/generator
"""

import logging
from ..state import EstadoRAG

logger = logging.getLogger(__name__)


def direct_answer_node(state: EstadoRAG) -> dict:
    """
    Nó direct_answer: retorna resposta direta do judge.
    
    Input: resposta_direta
    Output: resposta_gerada
    
    Args:
        state: EstadoRAG
        
    Returns:
        Dict com resposta_gerada
    """
    resposta = state.get("resposta_direta", "")
    
    logger.info(f"⚡ Retornando resposta direta do judge...")
    logger.debug(f"   Resposta: {resposta[:100]}...")
    
    return {
        "resposta_gerada": resposta,
    }
