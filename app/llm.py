"""
LLM Provider abstraction.
Supports: DeepSeek API, local Qwen via Ollama, or direct Transformers.
"""

import json
from typing import Any
from openai import OpenAI

from .config import load_config


class LLMProvider:
    """Unified LLM interface for multiple backends."""

    def __init__(self, config=None, provider: str = None):
        if config is None:
            config = load_config()
        self.cfg = config.llm
        self.provider = provider or self.cfg.provider

        if self.provider == "deepseek":
            self._client = OpenAI(
                api_key=self.cfg.deepseek.api_key,
                base_url=self.cfg.deepseek.base_url,
            )
            self._model = self.cfg.deepseek.model
            self._temperature = self.cfg.deepseek.temperature
            self._max_tokens = self.cfg.deepseek.max_tokens

        elif self.provider == "ollama":
            self._client = OpenAI(
                api_key="ollama",
                base_url=self.cfg.ollama.base_url + "/v1",
            )
            self._model = self.cfg.ollama.model
            self._temperature = self.cfg.ollama.temperature
            self._max_tokens = self.cfg.ollama.max_tokens

        elif self.provider == "qwen_local":
            self._model_path = self.cfg.qwen_local.model_path
            self._device = self.cfg.qwen_local.device
            self._temperature = self.cfg.qwen_local.temperature
            self._max_tokens = self.cfg.qwen_local.max_tokens
            self._local_model = None  # lazy load

        else:
            raise ValueError(f"不支持 LLM provider: {self.provider}")

    def chat(
        self,
        messages: list[dict[str, str]],
        tools: list[dict] | None = None,
        stream: bool = False,
    ) -> str:
        """Send a chat request and return the response text."""
        if self.provider in ("deepseek", "ollama"):
            return self._chat_openai_compatible(messages, tools, stream)
        elif self.provider == "qwen_local":
            return self._chat_local(messages, tools)
        raise RuntimeError(f"未知 provider: {self.provider}")

    def _chat_openai_compatible(
        self, messages, tools, stream
    ) -> str:
        kwargs = dict(
            model=self._model,
            messages=messages,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        if stream:
            chunks = []
            response = self._client.chat.completions.create(
                **kwargs, stream=True
            )
            for chunk in response:
                delta = chunk.choices[0].delta
                if delta.content:
                    chunks.append(delta.content)
            return "".join(chunks)
        else:
            response = self._client.chat.completions.create(**kwargs)
            msg = response.choices[0].message

            if msg.tool_calls:
                return json.dumps(
                    [
                        {
                            "name": tc.function.name,
                            "arguments": json.loads(tc.function.arguments),
                        }
                        for tc in msg.tool_calls
                    ],
                    ensure_ascii=False,
                )

            return msg.content or ""

    def _chat_local(self, messages, tools) -> str:
        """Local Qwen model via Transformers (lazy load)."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self._local_model is None:
            print(f"[LLM] Loading local model from {self._model_path} ...")
            self._tokenizer = AutoTokenizer.from_pretrained(
                self._model_path, trust_remote_code=True
            )
            self._local_model = AutoModelForCausalLM.from_pretrained(
                self._model_path,
                torch_dtype=torch.float16 if self._device == "cuda" else torch.float32,
                device_map=self._device,
                trust_remote_code=True,
            )
            print("[LLM] Model loaded.")

        text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer(text, return_tensors="pt").to(self._device)
        with torch.no_grad():
            outputs = self._local_model.generate(
                **inputs,
                max_new_tokens=self._max_tokens,
                temperature=self._temperature,
                do_sample=True,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        response = self._tokenizer.decode(
            outputs[0][len(inputs.input_ids[0]):],
            skip_special_tokens=True,
        )
        return response.strip()
