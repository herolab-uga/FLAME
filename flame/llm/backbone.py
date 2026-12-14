"""Language-model backbone.

The backbone is adapted with LoRA of rank 32, scaling 64 and dropout 0.05 on the
attention query, key, value and output projections and on the feed-forward
projections. Base weights are held in 4-bit normal float while all active
computation runs in bfloat16, which is what makes adapting a 70B model feasible
on two devices. Decoding is deterministic at temperature zero so that a repeated
evaluation reproduces the same episode.

Memory reaches the model as input embeddings: the placeholder positions of the
prompt are replaced by the projected memory tokens, so no vocabulary entry has
to be reserved and the same interface works for any backbone.

The dependencies are optional. Anything that only needs the prompt, the parser
or the memory - most of the evaluation harness and all of the tests - runs
without them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Protocol, Tuple

import torch

LORA_TARGETS: Tuple[str, ...] = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)


@dataclass
class BackboneConfig:
    model_name: str = ""
    lora_rank: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    load_in_4bit: bool = True
    compute_dtype: str = "bfloat16"
    max_new_tokens: int = 256
    temperature: float = 0.0
    device_map: str = "auto"
    trust_remote_code: bool = False


class Backbone(Protocol):
    """What the policy requires of a language model."""

    embedding_width: int

    def generate(self, prompt: str, memory_embeddings: Optional[torch.Tensor] = None) -> str:
        ...


class CausalBackbone:
    """A causal language model with low-rank adapters.

    Requires ``transformers``; four-bit loading additionally requires
    ``bitsandbytes`` and adapters require ``peft``. The import is deferred so
    that the rest of the package has no hard dependency on them.
    """

    def __init__(self, config: BackboneConfig):
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:      # pragma: no cover - environment dependent
            raise ImportError(
                "the language-model backbone needs `transformers`; install the optional "
                "dependencies listed in requirements.txt"
            ) from exc

        if not config.model_name:
            raise ValueError("set BackboneConfig.model_name to a local path or model identifier")

        self.config = config
        dtype = getattr(torch, config.compute_dtype)
        quantization = None
        if config.load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
                quantization = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_use_double_quant=True,
                )
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise ImportError(
                    "four-bit loading needs `bitsandbytes`; set load_in_4bit=False to run in "
                    "bfloat16 instead"
                ) from exc

        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_name, trust_remote_code=config.trust_remote_code
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            quantization_config=quantization,
            torch_dtype=dtype,
            device_map=config.device_map,
            trust_remote_code=config.trust_remote_code,
        )
        self.embedding_width = int(self.model.get_input_embeddings().embedding_dim)

    def attach_adapters(self) -> None:
        """Wrap the backbone in LoRA adapters. The base weights stay frozen."""
        try:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        except ImportError as exc:      # pragma: no cover - environment dependent
            raise ImportError("low-rank adaptation needs `peft`") from exc

        if self.config.load_in_4bit:
            self.model = prepare_model_for_kbit_training(self.model)
        self.model = get_peft_model(
            self.model,
            LoraConfig(
                r=self.config.lora_rank,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                target_modules=list(LORA_TARGETS),
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )

    def embed(self, prompt: str, memory_embeddings: Optional[torch.Tensor] = None,
              placeholder: str = "<|memory|>") -> Tuple[torch.Tensor, torch.Tensor]:
        """Tokenise a prompt and splice the projected memory into it.

        Every placeholder occurrence consumes one memory token, in order. A
        mismatch is an error rather than a silent truncation: it would mean the
        descriptors and the projected tokens had drifted apart.
        """
        embeddings = self.model.get_input_embeddings()
        segments = prompt.split(placeholder)
        pieces: List[torch.Tensor] = []
        device = next(self.model.parameters()).device

        expected = len(segments) - 1
        available = 0 if memory_embeddings is None else memory_embeddings.shape[0]
        if expected != available:
            raise ValueError(
                f"prompt has {expected} memory placeholders but {available} tokens were projected"
            )

        for index, segment in enumerate(segments):
            if segment:
                ids = self.tokenizer(segment, return_tensors="pt", add_special_tokens=index == 0)
                pieces.append(embeddings(ids["input_ids"].to(device))[0])
            if index < expected:
                pieces.append(memory_embeddings[index].unsqueeze(0).to(device))

        sequence = torch.cat(pieces, dim=0).unsqueeze(0)
        attention = torch.ones(sequence.shape[:2], dtype=torch.long, device=device)
        return sequence, attention

    @torch.no_grad()
    def generate(self, prompt: str, memory_embeddings: Optional[torch.Tensor] = None) -> str:
        sequence, attention = self.embed(prompt, memory_embeddings)
        output = self.model.generate(
            inputs_embeds=sequence,
            attention_mask=attention,
            max_new_tokens=self.config.max_new_tokens,
            do_sample=False,                 # temperature zero: deterministic decoding
            pad_token_id=self.tokenizer.pad_token_id,
        )
        return self.tokenizer.decode(output[0], skip_special_tokens=True).strip()


def trainable_parameters(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
