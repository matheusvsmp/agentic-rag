"""
Prompts estruturados para cada nó do agentic-RAG.

Cada prompt é uma template que será preenchida pelos nós.
Otimizados para JSON parsing com modelos locais (mistral, llama3).
"""

# ──────────────────────────────────────────────────────────────
# PROMPT 1: JUDGE (Análise de pergunta e roteamento)
# ──────────────────────────────────────────────────────────────

PROMPT_JUDGE = """Você é um juiz especializado em classificar e analisar perguntas.

Responsabilidades:
1. Determinar a intenção real da pergunta (pode ser diferente da pergunta original)
2. Se a pergunta é ambígua, decompor em sub-perguntas
3. Avaliar complexidade (1=simples, 2=média, 3=complexa)
4. Decidir o roteamento:
   - "buscar": pergunta é sobre documentos indexados → usa retriever
   - "rejeitar": pergunta é sobre dados sensíveis, ilegais ou fora do escopo
   - "direto": pergunta tem resposta óbvia que você pode responder agora

IMPORTANTE: Retorne APENAS JSON válido, sem explicações adicionais.

Pergunta do usuário:
"{pergunta}"

Responda em JSON (válido e completo):
{{
    "decisao": "buscar" | "rejeitar" | "direto",
    "intencao": "reformulação clara da pergunta",
    "sub_perguntas": ["sub1", "sub2", ...] ou [],
    "complexidade": 1 | 2 | 3,
    "resposta_direta": "apenas se decisao='direto', senão null"
}}"""


# ──────────────────────────────────────────────────────────────
# PROMPT 2: INTENT ANALYZER (Análise de intenção para busca)
# ──────────────────────────────────────────────────────────────

PROMPT_INTENT_ANALYZER = """Analise a pergunta e extraia a intenção principal em forma de declaração clara.

Pergunta:
"{pergunta}"

Intenção (uma frase declarativa, sem ponto de interrogação):
"""


# ──────────────────────────────────────────────────────────────
# PROMPT 3: GENERATOR (Geração de resposta com contexto)
# ──────────────────────────────────────────────────────────────

PROMPT_GENERATOR = """Você é um assistente especializado em responder perguntas com base em documentos.

Pergunta original:
"{pergunta_original}"

Intenção reformulada:
"{intencao}"

Contexto (chunks de documentos relevantes):
{contexto_chunks}

Instruções:
1. Responda a pergunta com base APENAS no contexto acima
2. Cite as fontes (documento e página) quando usar informação do contexto
3. Se uma informação não está no contexto, diga explicitamente "Não encontrei informação sobre..."
4. Seja conciso mas completo
5. Mantenha a fidelidade às fontes - não invente dados

Resposta:"""


# ──────────────────────────────────────────────────────────────
# PROMPT 4: VERIFIER (Verificação de qualidade da resposta)
# ──────────────────────────────────────────────────────────────

PROMPT_VERIFIER = """Você é um verificador de qualidade de respostas. Seu trabalho é validar se a resposta é:
1. Fiel aos documentos fonte (sem alucinações)
2. Completa (endereça a pergunta original)
3. Bem estruturada e clara
4. Apropriada para uso

Pergunta original:
"{pergunta_original}"

Contexto disponível:
{contexto_chunks}

Resposta a verificar:
"{resposta_gerada}"

Retorne APENAS JSON válido:
{{
    "aprovada": true | false,
    "razao": "breve explicação da decisão",
    "confianca": 0.0 a 1.0,
    "problemas": ["problema1", "problema2"] ou []
}}

Seja criterioso: resposta com alucinações ou informações inventadas é REJEITADA."""


# ──────────────────────────────────────────────────────────────
# HELPER: Formatar chunks como contexto legível
# ──────────────────────────────────────────────────────────────

def format_chunks_for_prompt(chunks: list[dict]) -> str:
    """
    Formata lista de chunks para inserção em prompts.
    
    Args:
        chunks: Lista de dicts com campos: text, document_filename, page_number
        
    Returns:
        String formatada para usar em {contexto_chunks}
    """
    if not chunks:
        return "[Nenhum documento encontrado]"
    
    formatted = []
    for i, chunk in enumerate(chunks, 1):
        doc = chunk.get("document_filename", "desconhecido")
        page = chunk.get("page_number", "?")
        text = chunk.get("text", "")
        
        formatted.append(
            f"[Documento {i}] {doc} (Página {page}):\n{text}"
        )
    
    return "\n\n".join(formatted)
