"""
Exceções específicas para agentes RAG.

Hierarquia:
- AgentException (base)
  ├─ JudgmentError: Falha no nó judge
  ├─ RetrievalError: Falha no nó retriever
  ├─ RerankerError: Falha no nó reranker
  ├─ GenerationError: Falha no nó generator
  └─ VerificationError: Falha no nó verifier
"""


class AgentException(Exception):
    """Exceção base para todos os erros de agentes."""
    pass


class JudgmentError(AgentException):
    """Falha ao processar pergunta no nó judge (análise, decomposição, roteamento)."""
    pass


class RetrievalError(AgentException):
    """Falha ao buscar chunks no banco vetorial (nó retriever)."""
    pass


class RerankerError(AgentException):
    """Falha ao reranquear chunks com Cohere (nó reranker)."""
    pass


class GenerationError(AgentException):
    """Falha ao gerar resposta com LLM (nó generator)."""
    pass


class VerificationError(AgentException):
    """Falha ao verificar qualidade da resposta (nó verifier)."""
    pass
