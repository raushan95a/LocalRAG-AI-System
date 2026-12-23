"""Local Qwen3 chat model with token streaming."""

import threading
from collections.abc import Iterator

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)


class _StopOnEvent(StoppingCriteria):
    """Ends generation as soon as the given event is set."""

    def __init__(self, event: threading.Event):
        self.event = event

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor, **kwargs) -> torch.Tensor:
        return torch.full(
            (input_ids.shape[0],), self.event.is_set(), dtype=torch.bool, device=input_ids.device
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

        # The model is shared by every browser session. Only one answer is
        # generated at a time: a new request cancels the previous one. This
        # never waits on the previous *reader*, which Streamlit may abandon
        # without closing when a run is interrupted.
        self._start_lock = threading.Lock()
        self._current: tuple[threading.Event, threading.Thread] | None = None

    def stream_chat(
        self,
        messages: list[dict],
        max_new_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.8,
    ) -> Iterator[str]:
        """
        Yield the reply to a chat-format conversation piece by piece.

        If the caller stops reading early (user pressed Stop, or the page
        reran), generation is cancelled instead of running on in the background.
        Errors inside generation are re-raised here immediately.
        """
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        # Generous timeout: the first token can be slow on CPU or a cold GPU
        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=300.0
        )
        stop = threading.Event()
        errors: list[BaseException] = []

        def run() -> None:
            try:
                self.model.generate(
                    **inputs,
                    streamer=streamer,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=20,  # sampling values recommended for Qwen3-Instruct-2507
                    stopping_criteria=StoppingCriteriaList([_StopOnEvent(stop)]),
                )
            except BaseException as exc:  # e.g. CUDA out of memory
                errors.append(exc)
                streamer.end()  # unblock the reader instead of waiting for the timeout

        thread = threading.Thread(target=run, daemon=True)
        with self._start_lock:  # held only briefly, never across a yield
            if self._current is not None:
                previous_stop, previous_thread = self._current
                previous_stop.set()       # cancel the unfinished answer
                previous_thread.join()    # ends within one token step
            self._current = (stop, thread)
            thread.start()

        try:
            yield from streamer
        finally:
            stop.set()  # no-op if generation already finished
            thread.join()

        if errors:
            raise RuntimeError(f"Answer generation failed: {errors[0]}") from errors[0]
