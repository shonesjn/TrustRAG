"""Local LLM client abstraction supporting Ollama and Hugging Face."""

from __future__ import annotations

from typing import Protocol

import httpx

from app.config import Settings


class LLMClientError(RuntimeError):
    """Raised when the configured LLM backend fails or is unreachable."""


class LLMClient(Protocol):
    """Minimal interface for text-generation backends."""

    model_name: str

    def generate(self, prompt: str, temperature: float = 0.1, max_tokens: int = 512) -> str:
        """Generate a completion string for the given prompt."""
        ...


class OllamaClient:
    """Calls a local Ollama server via its REST /api/generate endpoint."""

    def __init__(
        self,
        model_name: str = "llama3.2",
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def generate(self, prompt: str, temperature: float = 0.1, max_tokens: int = 512) -> str:
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        try:
            response = httpx.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise LLMClientError(
                f"Cannot reach Ollama at {self.base_url}. "
                f"Install/start Ollama and run `ollama pull {self.model_name}`, "
                "or set LLM_PROVIDER=huggingface."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMClientError(f"Ollama generation failed: {exc}") from exc

        data = response.json()
        return str(data.get("response", "")).strip()


class HuggingFaceClient:
    """Runs a local Hugging Face text-generation / seq2seq pipeline."""

    def __init__(self, model_name: str = "google/flan-t5-base") -> None:
        self.model_name = model_name
        self._pipeline = None

    def _load_pipeline(self):
        if self._pipeline is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

            try:
                tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
                self._pipeline = pipeline("text2text-generation", model=model, tokenizer=tokenizer)
            except Exception:
                self._pipeline = pipeline("text-generation", model=self.model_name)
        return self._pipeline

    def generate(self, prompt: str, temperature: float = 0.1, max_tokens: int = 256) -> str:
        pipe = self._load_pipeline()
        do_sample = temperature > 0.0
        outputs = pipe(
            prompt,
            max_new_tokens=max_tokens,
            do_sample=do_sample,
            **({"temperature": temperature} if do_sample else {}),
        )
        if not outputs:
            return ""
        text = outputs[0].get("generated_text", "")
        if text.startswith(prompt):
            text = text[len(prompt) :]
        return text.strip()


def create_llm_client(cfg: Settings) -> LLMClient:
    """Instantiate the configured LLM backend."""
    if cfg.llm_provider == "huggingface":
        return HuggingFaceClient(model_name=cfg.hf_llm_model)
    return OllamaClient(
        model_name=cfg.ollama_model,
        base_url=cfg.ollama_base_url,
        timeout=cfg.ollama_timeout,
    )
