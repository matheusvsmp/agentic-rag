"""
Nó Generator: Geração de resposta.

Responsabilidades:
- Gerar resposta com base em chunks
- Citar fontes
- Auto-incrementar tentativas (via operator.add)
"""

import logging
from ..state import EstadoRAG
from ..llm_wrapper import OllamaClient
from ..prompts import PROMPT_GENERATOR, format_chunks_for_prompt
from ..exceptions import GenerationError
from ...config import settings

logger = logging.getLogger(__name__)


def generator_node(state: EstadoRAG) -> dict:
    """
    Nó generator: gera resposta baseada em chunks.
    
    Input: pergunta_original, intencao, chunks_top
    Output: resposta_gerada, tentativas (+1)
    
    Args:
        state: EstadoRAG
        
    Returns:
        Dict com resposta_gerada e tentativas (incrementa +1)
    """
    pergunta = state["pergunta_original"]
    intencao = state.get("intencao", pergunta)
    chunks = state.get("chunks_top", [])
    tentativas = state.get("tentativas", 0)
    
    logger.info(f"📝 Generator gerando resposta (tentativa #{tentativas + 1})...")
    
    try:
        # Formatar chunks como contexto
        contexto = format_chunks_for_prompt(chunks)
        
        # Criar cliente LLM
        generator_llm = OllamaClient(
            model_name=settings.GENERATION_MODEL,
            temperature=settings.GENERATOR_TEMPERATURE,
        )
        
        # Preparar prompt
        prompt = PROMPT_GENERATOR.format(
            pergunta_original=pergunta,
            intencao=intencao,
            contexto_chunks=contexto,
        )
        
        # Gerar resposta
        resposta = generator_llm.invoke(
            prompt=prompt,
            max_tokens=1024,
        )
        
        logger.info(f"  ✓ Resposta gerada ({len(resposta)} chars)")
        logger.debug(f"  Resposta: {resposta[:200]}...")
        
        # Retornar com tentativas auto-incrementada
        return {
            "resposta_gerada": resposta,
            "tentativas": 1,  # operator.add soma +1 automaticamente
        }
        
    except Exception as e:
        logger.error(f"❌ Erro no generator: {e}")
        raise GenerationError(f"Falha na geração de resposta: {e}")
