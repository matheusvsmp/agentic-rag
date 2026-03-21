"""
Configuração centralizada do projeto RAG usando Pydantic Settings.

Todas as constantes, paths e configurações de modelos são definidas aqui,
facilitando testes e mudanças via variáveis de ambiente.
"""

from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Configurações principais do aplicativo RAG."""

    # Configuração de Diretórios
    DATA_DIR: Path = Field(
        default=Path("data"),
        description="Diretório raiz para documentos e registros"
    )
    DOCUMENTS_DIR: Path = Field(
        default=Path("data/documents"),
        description="Diretório contendo documentos a processar (PDF, DOCX, TXT, etc)"
    )
    REGISTRY_FILE: Path = Field(
        default=Path("data/registry.json"),
        description="Arquivo JSON que rastreia hashes de documentos processados"
    )

    # Configuração de Qdrant
    QDRANT_HOST: str = Field(
        default="localhost",
        description="Host do servidor Qdrant"
    )
    QDRANT_PORT: int = Field(
        default=6333,
        description="Porta do servidor Qdrant"
    )
    QDRANT_COLLECTION: str = Field(
        default="rag_documents",
        description="Nome da coleção no Qdrant"
    )

    # Configuração de Embeddings
    EMBEDDING_MODEL: str = Field(
        default="mxbai-embed-large",
        description="Modelo Ollama para embeddings (saída: 1024 dimensões)"
    )
    EMBEDDING_DIMENSION: int = Field(
        default=1024,
        description="Dimensão dos vetores de embedding (mxbai-embed-large = 1024)"
    )

    # Configuração de Chunking
    CHUNK_SIZE: int = Field(
        default=500,
        description="Tamanho de cada chunk em palavras (não caracteres)"
    )
    CHUNK_OVERLAP: int = Field(
        default=50,
        description="Overlap entre chunks consecutivos (em palavras)"
    )

    # Configuração de Ollama
    OLLAMA_BASE_URL: str = Field(
        default="http://localhost:11434",
        description="URL base da API Ollama"
    )

    # Configuração de Modelos de IA
    GENERATION_MODEL: str = Field(
        default="llama3",
        description="Modelo Ollama para geração de respostas"
    )
    JUDGE_MODEL: str = Field(
        default="mistral",
        description="Modelo Ollama para avaliação de qualidade de resposta"
    )
    VERIFIER_MODEL: str = Field(
        default="mistral",
        description="Modelo Ollama para verificação de respostas"
    )

    # Configuração de Cohere (Reranking)
    COHERE_API_KEY: Optional[str] = Field(
        default=None,
        description="Chave da API Cohere para reranking (via .env)"
    )

    # Configuração de Agentes LangGraph
    MAX_RETRIES: int = Field(
        default=2,
        description="Número máximo de tentativas de geração antes de encerrar (max >= 2)"
    )
    JUDGE_TEMPERATURE: float = Field(
        default=0.3,
        description="Temperatura para nó judge (determinístico, baixa variabilidade)"
    )
    GENERATOR_TEMPERATURE: float = Field(
        default=0.7,
        description="Temperatura para nó generator (criativo mas consistente)"
    )
    VERIFIER_TEMPERATURE: float = Field(
        default=0.2,
        description="Temperatura para nó verifier (determinístico, JSON estruturado)"
    )

    # Configuração de Logging
    LOG_LEVEL: str = Field(
        default="INFO",
        description="Nível de logging (DEBUG, INFO, WARNING, ERROR, CRITICAL)"
    )

    class Config:
        """Carrega variáveis de ambiente do arquivo .env automaticamente."""
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True
        extra = "ignore"  # Ignora campos extras no .env para maior flexibilidade


# Instância global singleton
settings = Settings()


def validate_settings() -> bool:
    """
    Valida que as configurações críticas estão presentes.
    
    Returns:
        bool: True se tudo está OK, False caso contrário.
    """
    if not settings.DOCUMENTS_DIR.exists():
        print(f"⚠️  Diretório de documentos não existe: {settings.DOCUMENTS_DIR}")
        print(f"   Criando: {settings.DOCUMENTS_DIR}")
        settings.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

    if settings.COHERE_API_KEY is None:
        print("⚠️  COHERE_API_KEY não definida em .env (reranking desabilitado)")

    # Validar modelos disponíveis no Ollama
    try:
        import ollama
        available = {m.model for m in ollama.list().models}
        required = {
            settings.GENERATION_MODEL,
            settings.JUDGE_MODEL,
            settings.VERIFIER_MODEL,
            settings.EMBEDDING_MODEL,
        }
        for model in required:
            # Ollama lista como "model:latest" — aceitar match parcial
            if not any(model in name for name in available):
                print(f"⚠️  Modelo '{model}' não encontrado no Ollama. Execute: ollama pull {model}")
    except Exception as e:
        print(f"⚠️  Não foi possível verificar modelos Ollama: {e}")

    return True
