"""
Nó Judge: Análise de pergunta e roteamento.

Responsabilidades:
- Analisar pergunta do usuário
- Extrair intenção e complexidade
- Decidir roteamento: "buscar" | "rejeitar" | "direto"
- Decompor em sub-perguntas se necessário
"""

import logging
from ..state import EstadoRAG
from ..llm_wrapper import OllamaClient
from ..prompts import PROMPT_JUDGE
from ..exceptions import JudgmentError
from ...config import settings

logger = logging.getLogger(__name__)


def judge_node(state: EstadoRAG) -> dict:
    """
    Nó judge: avalia pergunta e decide estratégia.
    
    Input: pergunta_original
    Output: intencao, sub_perguntas, complexidade, decisao_juiz, resposta_direta
    
    Args:
        state: EstadoRAG com pergunta_original
        
    Returns:
        Dict com campos atualizados no estado
    """
    pergunta = state["pergunta_original"]
    logger.info(f"🧠 Judge analisando: {pergunta[:60]}...")
    
    try:
        # Criar cliente LLM com temperatura baixa (determinístico)
        judge_llm = OllamaClient(
            model_name=settings.JUDGE_MODEL,
            temperature=settings.JUDGE_TEMPERATURE,
        )
        
        # Preparar prompt
        prompt = PROMPT_JUDGE.format(pergunta=pergunta)
        
        # Invocar com parsing JSON
        resultado = judge_llm.invoke_json(
            prompt=prompt,
            max_tokens=500,
            error_type=JudgmentError,
        )
        
        # Validar campos obrigatórios
        decisao = resultado.get("decisao", "buscar").lower()
        if decisao not in ["buscar", "rejeitar", "direto"]:
            logger.warning(f"Decisão inválida '{decisao}', usando 'buscar'")
            decisao = "buscar"
        
        intencao = resultado.get("intencao", pergunta)
        sub_perguntas = resultado.get("sub_perguntas", [])
        complexidade = resultado.get("complexidade", 1)
        resposta_direta = resultado.get("resposta_direta", None)
        
        # Validar complexidade
        if not isinstance(complexidade, int) or complexidade < 1 or complexidade > 3:
            complexidade = 1
        
        # Log resultado
        logger.info(f"  ✓ Decisão: '{decisao}'")
        logger.info(f"  ✓ Intenção: {intencao[:60]}...")
        logger.info(f"  ✓ Complexidade: {complexidade}/3")
        if sub_perguntas:
            logger.info(f"  ✓ Sub-perguntas: {len(sub_perguntas)}")
            for i, sp in enumerate(sub_perguntas[:3], 1):
                logger.debug(f"    [{i}] {sp}")
        
        # Retornar estado atualizado
        return {
            "decisao_juiz": decisao,
            "intencao": intencao,
            "sub_perguntas": sub_perguntas,
            "complexidade": complexidade,
            "resposta_direta": resposta_direta,
        }
        
    except Exception as e:
        logger.error(f"❌ Erro no judge: {e}")
        raise JudgmentError(f"Falha na análise de pergunta: {e}")
