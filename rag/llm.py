"""Local Qwen3 chat model with token streaming."""

from collections.abc import Iterator
from threading import Thread

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)


class LocalLLM:
    def __init__(self, model_name: str, load_in_4bit: bool = True):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        has_gpu = torch.cuda.is_available()
        self.device_name = torch.cuda.get_device_name(0) if has_gpu else "CPU"

        # use_kernels=False: hub kernels (e.g. Liger) need triton, which Windows lacks
        kwargs = {"dtype": "auto", "device_map": "auto", "use_kernels": False}
        if has_gpu and load_in_4bit:
            # 4-bit NF4 shrinks a 4B model from ~8 GB to ~2.5 GB of VRAM
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        self.quantized = "quantization_config" in kwargs
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs).eval()

    def stream_chat(
        self,
        messages: list[dict],
        max_new_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.8,
    ) -> Iterator[str]:
        """Yield the reply to a chat-format conversation piece by piece."""
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        # Generous timeout: the first token can be slow on CPU or a cold GPU
        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=300.0
        )
        generation = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=20,  # sampling values recommended for Qwen3-Instruct-2507
        )
        thread = Thread(target=self.model.generate, kwargs=generation, daemon=True)
        thread.start()
        yield from streamer
        thread.join()
