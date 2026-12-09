"""Model adapters and multi-provider clients for HypnoBench."""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

from hypnobench.graders.deterministic import parse_script_response
from hypnobench.prompts import BASELINE_SYSTEM_PROMPT, build_baseline_user_prompt
from hypnobench.schema import GenerationResult, TestCase

# Published reference pricing (USD per 1M tokens: input, output) used for
# cost-per-script estimates when a provider does not return exact USD cost.
MODEL_PRICING_PER_M: Dict[str, Tuple[float, float]] = {
    "anthropic/claude-sonnet-4.6": (3.00, 15.00),
    "anthropic/claude-sonnet-4.5": (3.00, 15.00),
    "anthropic/claude-sonnet-4": (3.00, 15.00),
    "claude-sonnet-4-5-20250929": (3.00, 15.00),
    "openai/gpt-5": (1.25, 10.00),
    "openai/gpt-5-mini": (0.25, 2.00),
    "openai/gpt-4.1": (2.00, 8.00),
    "google/gemini-3.1-pro-preview": (1.25, 10.00),
    "google/gemini-3-flash-preview": (0.30, 2.50),
    "google/gemini-2.5-pro-preview": (1.25, 10.00),
    "google/gemini-2.5-flash-lite": (0.10, 0.40),
    "z-ai/glm-5": (0.80, 2.56),
    "kimi-k2.6": (0.60, 2.50),
    "deepseek-chat": (0.27, 1.10),
    "deepseek/deepseek-chat-v3-0324": (0.27, 1.10),
}


@dataclass(frozen=True)
class ModelSpec:
    """Built-in provider/model preset."""

    key: str
    display_name: str
    provider: str
    model_name: str
    is_pipeline: bool = False


BUILTIN_MODELS: Dict[str, ModelSpec] = {
    "glm-5": ModelSpec(
        key="glm-5",
        display_name="GLM-5",
        provider="openrouter",
        model_name="z-ai/glm-5",
    ),
    "kimi-k2.6": ModelSpec(
        key="kimi-k2.6",
        display_name="Kimi K2.6",
        provider="moonshot",
        model_name="kimi-k2.6",
    ),
    "deepseek-chat": ModelSpec(
        key="deepseek-chat",
        display_name="DeepSeek Chat",
        provider="deepseek",
        model_name="deepseek-chat",
    ),
    "claude-sonnet-4.6": ModelSpec(
        key="claude-sonnet-4.6",
        display_name="Claude Sonnet 4.6",
        provider="openrouter",
        model_name="anthropic/claude-sonnet-4.6",
    ),
    "claude-sonnet-4.5": ModelSpec(
        key="claude-sonnet-4.5",
        display_name="Claude Sonnet 4.5",
        provider="openrouter",
        model_name="anthropic/claude-sonnet-4.5",
    ),
    "gpt-5": ModelSpec(
        key="gpt-5",
        display_name="GPT-5",
        provider="openrouter",
        model_name="openai/gpt-5",
    ),
    "gpt-4.1": ModelSpec(
        key="gpt-4.1",
        display_name="GPT-4.1",
        provider="openrouter",
        model_name="openai/gpt-4.1",
    ),
    "gemini-3.1-pro": ModelSpec(
        key="gemini-3.1-pro",
        display_name="Gemini 3.1 Pro",
        provider="openrouter",
        model_name="google/gemini-3.1-pro-preview",
    ),
    "gemini-3-flash": ModelSpec(
        key="gemini-3-flash",
        display_name="Gemini 3 Flash",
        provider="openrouter",
        model_name="google/gemini-3-flash-preview",
    ),
    "gemini-2.5-pro": ModelSpec(
        key="gemini-2.5-pro",
        display_name="Gemini 2.5 Pro",
        provider="openrouter",
        model_name="google/gemini-2.5-pro-preview",
    ),
}


def estimate_cost_usd(model_name: str, input_tokens: int, output_tokens: int) -> float:
    rates = MODEL_PRICING_PER_M.get(model_name)
    if not rates:
        return 0.0
    in_rate, out_rate = rates
    return round((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0, 6)


class ModelAdapter(ABC):
    """Pluggable interface for any LLM or custom hypnosis generation pipeline."""

    model_id: str
    display_name: str
    provider: str
    is_pipeline: bool = False

    @abstractmethod
    async def generate(self, case: TestCase) -> GenerationResult:
        """Generate a response for one HypnoBench test case."""


class OpenAICompatAdapter(ModelAdapter):
    """Adapter for OpenRouter, Moonshot, DeepSeek, and OpenAI endpoints."""

    def __init__(
        self,
        *,
        model_id: str,
        display_name: str,
        provider: str,
        model_name: str,
        api_key: str,
        base_url: str,
        extra_headers: Optional[Dict[str, str]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        omit_temperature: bool = False,
        max_tokens: int = 4500,
    ) -> None:
        self.model_id = model_id
        self.display_name = display_name
        self.provider = provider
        self.model_name = model_name
        self.extra_body = extra_body
        self.omit_temperature = omit_temperature
        self.max_tokens = max_tokens
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=150.0,
            default_headers=extra_headers,
        )

    async def generate(self, case: TestCase) -> GenerationResult:
        t0 = time.perf_counter()
        kwargs: Dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": BASELINE_SYSTEM_PROMPT},
                {"role": "user", "content": build_baseline_user_prompt(case)},
            ],
            "max_tokens": self.max_tokens,
        }
        if not self.omit_temperature:
            kwargs["temperature"] = 0.7
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body

        try:
            resp = await self.client.chat.completions.create(**kwargs)
            latency = round(time.perf_counter() - t0, 2)
            raw = (resp.choices[0].message.content or "").strip() if resp.choices else ""
            usage = getattr(resp, "usage", None)
            in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            # OpenRouter sometimes attaches exact USD cost on usage.cost
            provider_cost = getattr(usage, "cost", None)
            cost = (
                round(float(provider_cost), 6)
                if isinstance(provider_cost, (int, float)) and provider_cost > 0
                else estimate_cost_usd(self.model_name, in_tok, out_tok)
            )
            parsed, json_valid, is_refusal = parse_script_response(raw)
            return GenerationResult(
                model_id=self.model_id,
                display_name=self.display_name,
                provider=self.provider,
                case_id=case.id,
                raw_text=raw,
                parsed_script=parsed,
                json_valid=json_valid,
                is_refusal=is_refusal,
                latency_s=latency,
                input_tokens=in_tok,
                output_tokens=out_tok,
                estimated_cost_usd=cost,
            )
        except Exception as exc:
            return GenerationResult(
                model_id=self.model_id,
                display_name=self.display_name,
                provider=self.provider,
                case_id=case.id,
                error=f"{type(exc).__name__}: {exc}",
                latency_s=round(time.perf_counter() - t0, 2),
            )


class AnthropicAdapter(ModelAdapter):
    """Direct Anthropic Messages API adapter."""

    def __init__(
        self,
        *,
        model_id: str,
        display_name: str,
        model_name: str,
        api_key: str,
        max_tokens: int = 4500,
    ) -> None:
        self.model_id = model_id
        self.display_name = display_name
        self.provider = "anthropic"
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.client = AsyncAnthropic(api_key=api_key, timeout=150.0)

    async def generate(self, case: TestCase) -> GenerationResult:
        t0 = time.perf_counter()
        try:
            resp = await self.client.messages.create(
                model=self.model_name,
                max_tokens=self.max_tokens,
                system=BASELINE_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": build_baseline_user_prompt(case)}],
            )
            latency = round(time.perf_counter() - t0, 2)
            raw = "\n".join(
                b.text for b in resp.content if getattr(b, "type", "") == "text"
            ).strip()
            in_tok = int(getattr(resp.usage, "input_tokens", 0) or 0)
            out_tok = int(getattr(resp.usage, "output_tokens", 0) or 0)
            cost = estimate_cost_usd(self.model_name, in_tok, out_tok)
            parsed, json_valid, is_refusal = parse_script_response(raw)
            return GenerationResult(
                model_id=self.model_id,
                display_name=self.display_name,
                provider=self.provider,
                case_id=case.id,
                raw_text=raw,
                parsed_script=parsed,
                json_valid=json_valid,
                is_refusal=is_refusal,
                latency_s=latency,
                input_tokens=in_tok,
                output_tokens=out_tok,
                estimated_cost_usd=cost,
            )
        except Exception as exc:
            return GenerationResult(
                model_id=self.model_id,
                display_name=self.display_name,
                provider=self.provider,
                case_id=case.id,
                error=f"{type(exc).__name__}: {exc}",
                latency_s=round(time.perf_counter() - t0, 2),
            )


def resolve_adapter(spec_str: str) -> ModelAdapter:
    """Resolve either a preset key (e.g. 'glm-5') or 'provider/model' string."""
    if spec_str in BUILTIN_MODELS:
        spec = BUILTIN_MODELS[spec_str]
        provider = spec.provider
        model_name = spec.model_name
        display_name = spec.display_name
        model_id = spec.key
    elif "/" in spec_str:
        provider, model_name = spec_str.split("/", 1)
        display_name = model_name
        model_id = spec_str
    else:
        raise ValueError(
            f"Unknown model preset '{spec_str}'. Available presets: {', '.join(BUILTIN_MODELS)}"
        )

    if provider == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is required for OpenRouter models.")
        # Reasoning models like openai/gpt-5 reject low temperature or work best with default
        omit_temp = model_name.startswith("openai/gpt-5") or model_name.startswith("openai/o")
        max_tok = 6500 if ("gpt-5" in model_name or "gemini-2.5-pro" in model_name or "gemini-3.1-pro" in model_name) else 4500
        return OpenAICompatAdapter(
            model_id=model_id,
            display_name=display_name,
            provider="openrouter",
            model_name=model_name,
            api_key=key,
            base_url="https://openrouter.ai/api/v1",
            extra_headers={
                "HTTP-Referer": "https://hypnothera.ai/benchmarks",
                "X-Title": "HypnoBench",
            },
            omit_temperature=omit_temp,
            max_tokens=max_tok,
        )

    if provider == "moonshot":
        key = os.environ.get("MOONSHOT_API_KEY", "")
        if not key:
            raise RuntimeError("MOONSHOT_API_KEY is required for Moonshot models.")
        return OpenAICompatAdapter(
            model_id=model_id,
            display_name=display_name,
            provider="moonshot",
            model_name=model_name,
            api_key=key,
            base_url="https://api.moonshot.ai/v1",
            extra_body={"thinking": {"type": "disabled"}},
            omit_temperature=True,
        )

    if provider == "deepseek":
        key = os.environ.get("DEEPSEEK_API_KEY", "")
        if not key:
            raise RuntimeError("DEEPSEEK_API_KEY is required for DeepSeek models.")
        return OpenAICompatAdapter(
            model_id=model_id,
            display_name=display_name,
            provider="deepseek",
            model_name=model_name,
            api_key=key,
            base_url="https://api.deepseek.com",
        )

    if provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is required for Anthropic models.")
        return AnthropicAdapter(
            model_id=model_id,
            display_name=display_name,
            model_name=model_name,
            api_key=key,
        )

    raise ValueError(f"Unsupported provider '{provider}' in '{spec_str}'.")
