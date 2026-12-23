from langchain_core.language_models import BaseChatModel

from config import settings
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module=r"google\.auth\.transport\.grpc")

class Fabrica:
    """Crea y devuelve el ChatModel de LangChain según el proveedor, sin ejecutar nada."""

    def crear(
        self,
        proveedor: str,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 8192,
        timeout: float = 60.0
    ) -> BaseChatModel:
    
        if proveedor == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(
                model=model or settings.gemini_model,
                google_api_key=settings.gemini_api_key,
                max_output_tokens=max_tokens,
                timeout=timeout,
            )

        if proveedor == "ollama":
            from langchain_ollama import ChatOllama

            return ChatOllama(
                model=model or settings.ollama_model,
                base_url=settings.ollama_base_url,
                temperature=temperature,
                num_predict=max_tokens,
            )

        raise ValueError(f"Proveedor desconocido: '{proveedor}'. Disponibles: ['gemini', 'ollama']")
