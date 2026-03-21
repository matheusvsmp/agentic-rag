"""
Wrapper para Ollama LLM.

Encapsula chamadas para modelos locais via API chat(),
com retry automático, parsing JSON nativo, e logging.
"""

import logging
import json
import re
from typing import Optional
import ollama

from ..config import settings
from .exceptions import GenerationError, JudgmentError, VerificationError

logger = logging.getLogger(__name__)


class OllamaClient:
    """
    Cliente para chamadas a modelos Ollama via API chat().

    Usa ollama.Client(host=...) para respeitar OLLAMA_BASE_URL do config.
    """

    def __init__(
        self,
        model_name: str,
        base_url: str = None,
        temperature: float = 0.7,
        timeout: int = 60,
        max_retries: int = 1,
    ):
        self.model_name = model_name
        self.base_url = base_url or settings.OLLAMA_BASE_URL
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.client = ollama.Client(host=self.base_url, timeout=self.timeout)

        logger.info(
            f"OllamaClient: model={model_name}, temp={temperature}, timeout={timeout}s"
        )

    def invoke(self, prompt: str, max_tokens: int = 2048) -> str:
        """
        Invoca modelo via chat() e retorna texto da resposta.

        Raises:
            GenerationError: Se modelo falhar após todas as tentativas.
        """
        last_error = None

        for attempt in range(self.max_retries + 1):
            try:
                logger.debug(
                    f"[{self.model_name}] Tentativa {attempt + 1}/{self.max_retries + 1}"
                )

                response = self.client.chat(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    options={
                        "temperature": self.temperature,
                        "num_predict": max_tokens,
                    },
                )

                text = response.message.content.strip()
                logger.debug(f"[{self.model_name}] Resposta OK ({len(text)} chars)")
                return text

            except Exception as e:
                last_error = e
                logger.warning(
                    f"[{self.model_name}] Erro na tentativa {attempt + 1}: {e}"
                )
                if attempt < self.max_retries:
                    continue

        logger.error(f"[{self.model_name}] Falha após {self.max_retries + 1} tentativas")
        raise GenerationError(
            f"Modelo {self.model_name} falhou após {self.max_retries + 1} tentativas: {last_error}"
        )

    def invoke_json(
        self,
        prompt: str,
        max_tokens: int = 2048,
        error_type: type = None,
    ) -> dict:
        """
        Invoca modelo com format='json' nativo do Ollama e retorna dict.

        O Ollama força output JSON válido quando format='json' é passado,
        eliminando necessidade de parsing frágil.

        Raises:
            error_type: Exceção customizada se parsing falhar.
        """
        if error_type is None:
            error_type = GenerationError

        last_error = None

        for attempt in range(self.max_retries + 1):
            try:
                logger.debug(
                    f"[{self.model_name}] JSON tentativa {attempt + 1}/{self.max_retries + 1}"
                )

                response = self.client.chat(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    format="json",
                    options={
                        "temperature": self.temperature,
                        "num_predict": max_tokens,
                    },
                )

                text = response.message.content.strip()
                data = self._parse_json(text)
                logger.debug(f"[{self.model_name}] JSON parseado OK")
                return data

            except json.JSONDecodeError as e:
                last_error = e
                logger.warning(
                    f"[{self.model_name}] JSON inválido na tentativa {attempt + 1}: {e}"
                )
                if attempt < self.max_retries:
                    continue
            except Exception as e:
                last_error = e
                logger.warning(
                    f"[{self.model_name}] Erro na tentativa {attempt + 1}: {e}"
                )
                if attempt < self.max_retries:
                    continue

        logger.error(f"[{self.model_name}] Falha JSON após {self.max_retries + 1} tentativas")
        raise error_type(
            f"Modelo {self.model_name} falhou JSON após {self.max_retries + 1} tentativas: {last_error}"
        )

    @staticmethod
    def _parse_json(text: str) -> dict:
        """Parseia JSON com fallback para extração via regex."""
        # Tentativa 1: parse direto
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Tentativa 2: extrair bloco JSON de markdown ```json ... ```
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if match:
            return json.loads(match.group(1))

        # Tentativa 3: encontrar primeiro { ... } na resposta
        match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))

        raise json.JSONDecodeError("Nenhum JSON encontrado na resposta", text, 0)
