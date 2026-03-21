"""
Nó Rejection: Rejeição de perguntas out-of-scope.

Responsabilidades:
- Retornar resposta de rejeição clara
- Explicar por que pergunta foi rejeitada
"""

import logging
from ..state import EstadoRAG

logger = logging.getLogger(__name__)


def rejection_node(state: EstadoRAG) -> dict:
    """
    Nó rejection: retorna resposta quando pergunta é rejeitada.
    
    Input: intencao
    Output: resposta_gerada
    
    Args:
        state: EstadoRAG
        
    Returns:
        Dict com resposta_gerada de rejeição
    """
    intencao = state.get("intencao", state["pergunta_original"])
    
    logger.info(f"🚫 Rejeitando pergunta fora do escopo...")
    logger.debug(f"   Intenção: {intencao}")
    
    resposta = (
        f"Desculpe, não posso responder sobre: '{intencao}'\n\n"
        f"Esta pergunta está fora do escopo dos documentos disponíveis "
        f"ou envolve tópicos sensíveis/ilegais.\n\n"
        f"Por favor, formule uma pergunta sobre os conteúdos indexados."
    )
    
    return {
        "resposta_gerada": resposta,
    }
