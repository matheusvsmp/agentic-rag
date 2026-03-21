"""
Estado compartilhado do grafo LangGraph.

EstadoRAG é a única fonte de verdade para todos os nós.
Usa Annotated para acumular dados (ex: chunks_coletados, tentativas).
"""

from typing import TypedDict, Annotated, Optional
import operator


class EstadoRAG(TypedDict, total=False):
    """
    Estado compartilhado entre nós LangGraph.
    
    Campos principais:
    - Input: pergunta_original (do usuário)
    - Judge (nó de decisão): intencao, sub_perguntas, complexidade, decisao_juiz, resposta_direta
    - Retriever: chunks_coletados (acumula a cada busca)
    - Reranker: chunks_top (seleção final)
    - Generator: resposta_gerada, tentativas (auto-incrementa)
    - Verifier: verificacao, fontes
    
    Annotated fields usam operator.add para acumular:
    - tentativas: Incrementa +1 a cada generator retry
    - chunks_coletados: Acumula chunks de múltiplas buscas
    """
    
    # ── INPUT ──────────────────────────────────────────────
    pergunta_original: str
    """Pergunta do usuário (entrada sempre presente)"""
    
    # ── JUDGE (nó: determina estratégia) ──────────────────
    intencao: str
    """Intenção extraída pelo judge (mais clara que pergunta_original)"""
    
    sub_perguntas: list[str]
    """Sub-perguntas decompostas pelo judge (ex: ["O que é?", "Qual é o impacto?"])"""
    
    complexidade: int
    """Nível de complexidade (1=simples, 2=média, 3=complexa) — usada para top-K dinâmico"""
    
    decisao_juiz: str
    """Roteamento: "buscar" | "rejeitar" | "direto"
    - "buscar": vai para retriever
    - "rejeitar": pergunta out-of-scope, não processada
    - "direto": judge forneceu resposta direta (sem busca)
    """
    
    resposta_direta: Optional[str]
    """Resposta fornecida pelo judge se decisao_juiz == "direto" """
    
    # ── RETRIEVER (busca iterativa) ────────────────────────
    chunks_coletados: Annotated[list, operator.add]
    """
    Chunks coletados de todas as buscas.
    Usa Annotated[list, operator.add] para acumular chunks de múltiplas sub_perguntas.
    Cada chunk é dict: {"text": str, "document_filename": str, "page_number": int, ...}
    """
    
    # ── RERANKER (filtra melhores) ────────────────────────
    chunks_top: list
    """
    Chunks após reranking (ordenados por score Cohere).
    Top-K dinâmico: {1: 3, 2: 5, 3: 8} baseado em complexidade.
    """
    
    # ── GENERATOR (cria resposta) ─────────────────────────
    resposta_gerada: str
    """Resposta gerada pelo LLM (llama3:8b) com base nos chunks_top"""
    
    tentativas: Annotated[int, operator.add]
    """
    Número de tentativas de geração.
    Usa Annotated[int, operator.add] para auto-incrementar (+1 a cada generator).
    Max: 2 tentativas. Se tentativas >= 2 ao sair de verifier → END (encerra).
    """
    
    # ── VERIFIER (valida resposta) ────────────────────────
    verificacao: dict
    """
    Resultado da verificação (dict com JSON):
    {
        "aprovada": bool,
        "razao": str,
        "confianca": float (0-1),
        "problemas": list[str]
    }
    Se aprovada=False E tentativas < 2 → retry no generator.
    Se aprovada=True OU tentativas >= 2 → END.
    """
    
    fontes: list
    """
    Lista de fontes citadas:
    [
        {
            "documento": str,
            "pagina": int,
            "score_combinado": float
        }
    ]
    Preenchido apenas no nó verifier.
    """
