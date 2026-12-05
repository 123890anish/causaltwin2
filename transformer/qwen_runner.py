"""PyTorch GPU runner for Qwen/Qwen3-1.7B with strict JSON object output."""

from __future__ import annotations

import json
import re
from typing import Sequence

from config.logging import traced_span
from embeddging.hybrid_search import RankedChunk
from transformer.schemas import QwenJsonResponse
from transformer.timing import timed

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*?(?=\{|\Z)", flags=re.DOTALL)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", flags=re.IGNORECASE)


def parse_qwen_json_output(
    raw_text: str,
    *,
    query: str,
    fallback_chunk_ids: Sequence[str] = (),
    device: str = "cpu",
) -> QwenJsonResponse:
    """Strip thinking/code-fence tags and parse Qwen output into QwenJsonResponse."""
    cleaned = _THINK_RE.sub("", raw_text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned).strip()
    cleaned = _FENCE_RE.sub("", cleaned).strip()

    # Extract outermost JSON object if extra prose surrounds it
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    candidate = cleaned[start : end + 1] if start != -1 and end > start else cleaned

    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return QwenJsonResponse(
                query=query,
                answer=str(parsed.get("answer", "")).strip() or cleaned,
                confidence=(
                    parsed.get("confidence", "medium")
                    if parsed.get("confidence") in {"high", "medium", "low"}
                    else "medium"
                ),
                key_points=[str(x) for x in parsed.get("key_points", [])],
                cited_chunk_ids=[
                    str(x)
                    for x in (parsed.get("cited_chunk_ids") or fallback_chunk_ids)
                ],
                device=device,
            )
    except (json.JSONDecodeError, ValueError, TypeError):
        pass

    return QwenJsonResponse(
        query=query,
        answer=cleaned or "No response generated.",
        confidence="low",
        key_points=[],
        cited_chunk_ids=list(fallback_chunk_ids),
        device=device,
    )


class Qwen3Generator:
    """Loads Qwen/Qwen3-1.7B on GPU (via PyTorch + accelerate/bitsandbytes) and returns JSON."""

    MODEL_NAME = "Qwen/Qwen3-1.7B"

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        *,
        load_in_4bit: bool = True,
        max_new_tokens: int = 96,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.has_cuda = torch.cuda.is_available()

        if self.has_cuda:
            print(f"CUDA Device: {torch.cuda.get_device_name(0)}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        model_kwargs: dict[str, object] = {
            "device_map": "auto",
            "use_kernels": False,
        }
        if self.has_cuda:
            if load_in_4bit:
                from transformers import BitsAndBytesConfig

                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
            else:
                model_kwargs["torch_dtype"] = torch.bfloat16

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        self.model.eval()
        self.device_label = str(self.model.device)
        print("Model device allocation:")
        print(getattr(self.model, "hf_device_map", self.device_label))

    def generate_json(
        self,
        query: str,
        ranked_chunks: Sequence[RankedChunk],
    ) -> QwenJsonResponse:
        """Send RRF-ranked chunks + query to Qwen3-1.7B and return a JSON object."""
        torch = self._torch
        chunk_ids = [rc.chunk.chunk_id for rc in ranked_chunks]

        def _build_prompt() -> str:
            context_blocks = [
                f"[{rc.chunk.chunk_id} | rrf={rc.rrf_score}]\n{rc.chunk.text}"
                for rc in ranked_chunks
            ]
            context_text = "\n\n".join(context_blocks) if context_blocks else "No context."

            system_prompt = (
                "You are CausalTwin's technical assistant. Answer the user query using ONLY "
                "the provided context chunks. Respond strictly with a valid JSON object "
                "with keys: answer (string), confidence ('high'|'medium'|'low'), "
                "key_points (array of strings), cited_chunk_ids (array of chunk_id strings). "
                "Do not include markdown fences or extra text outside the JSON object."
            )
            user_prompt = f"Context:\n{context_text}\n\nQuery: {query}"

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )

        with traced_span(
            "llm.qwen.generate",
            llm_model=self.model_name,
            llm_device=self.device_label,
            context_chunk_count=len(ranked_chunks),
            max_new_tokens=self.max_new_tokens,
        ) as span:
            prompt = timed("2. Context preparation", _build_prompt)

            inputs = timed(
                "3. Tokenization",
                lambda: self.tokenizer([prompt], return_tensors="pt").to(self.model.device),
            )

            with torch.inference_mode():
                outputs = timed(
                    "4. Qwen generation",
                    lambda: self.model.generate(
                        **inputs,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                    ),
                )

            input_token_count = int(inputs["input_ids"].shape[-1])
            generated = outputs[0][input_token_count:]
            output_token_count = int(generated.shape[-1])
            print("Input tokens:", input_token_count)
            print("Output tokens:", output_token_count)

            raw_text = self.tokenizer.decode(generated, skip_special_tokens=True)

            parsed = parse_qwen_json_output(
                raw_text,
                query=query,
                fallback_chunk_ids=chunk_ids,
                device=self.device_label,
            )

            setter = getattr(span, "set_attribute", None)
            if callable(setter):
                setter("llm.input_tokens", input_token_count)
                setter("llm.output_tokens", output_token_count)
                setter("llm.confidence", parsed.confidence)

            return parsed
