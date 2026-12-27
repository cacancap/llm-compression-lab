"""From-scratch Qwen3ForCausalLM-compatible student Transformer implementation.

Architecture reference:
- Qwen3ForCausalLM (Hugging Face `transformers`, Qwen team):
  RMSNorm (Pre-Norm) + Grouped-Query Attention (GQA) with RoPE and QK-Norm
  (no QKV bias) + SwiGLU MLP + residual connections + tied lm_head.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Qwen3StudentConfig:
    """Configuration for `MiniQwen3ForCausalLM`, aligned 1-to-1 with `Qwen3Config`."""

    vocab_size: int = 151936
    hidden_size: int = 384
    num_hidden_layers: int = 10
    num_attention_heads: int = 6
    num_key_value_heads: int = 2
    head_dim: int = 64
    intermediate_size: int = 1536
    max_position_embeddings: int = 512
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    attention_bias: bool = False
    attention_dropout: float = 0.0
    hidden_act: str = "silu"
    tie_word_embeddings: bool = True
    initializer_range: float = 0.02

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or self.hidden_size <= 0 or self.num_hidden_layers <= 0:
            raise ValueError("vocab_size, hidden_size, and num_hidden_layers must be positive.")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0 or self.head_dim <= 0:
            raise ValueError("num_attention_heads, num_key_value_heads, and head_dim must be positive.")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})."
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE.")
        if self.hidden_act != "silu":
            raise ValueError(f"Only hidden_act='silu' is supported, got {self.hidden_act!r}.")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Qwen3StudentConfig:
        valid_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_names}
        return cls(**filtered)

    @classmethod
    def from_json(cls, path: str | Path) -> Qwen3StudentConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return out_path

    def to_hf_config(self):
        """Convert to a Hugging Face `transformers.Qwen3Config`."""
        from transformers import Qwen3Config

        return Qwen3Config(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            hidden_act=self.hidden_act,
            max_position_embeddings=self.max_position_embeddings,
            initializer_range=self.initializer_range,
            rms_norm_eps=self.rms_norm_eps,
            rope_theta=self.rope_theta,
            attention_bias=self.attention_bias,
            attention_dropout=self.attention_dropout,
            tie_word_embeddings=self.tie_word_embeddings,
        )


class MiniRMSNorm(nn.Module):
    """Root Mean Square Layer Normalization matching `Qwen3RMSNorm`."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x_fp32 = hidden_states.to(torch.float32)
        variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        normed = x_fp32 * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * normed.to(input_dtype)


class MiniRotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) matching `Qwen3RotaryEmbedding`."""

    def __init__(self, head_dim: int, rope_theta: float = 1_000_000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float32)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dimensions of `x`."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to query and key tensors of shape `[B, H, T, head_dim]`."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand KV heads from `[B, H_kv, T, head_dim]` to `[B, H_kv * n_rep, T, head_dim]`."""
    batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    expanded = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, seq_len, head_dim)
    return expanded.reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)


class MiniQwen3Attention(nn.Module):
    """Grouped-Query Attention with QK-Norm, RoPE, and SDPA / explicit causal masking."""

    def __init__(self, config: Qwen3StudentConfig, use_sdpa: bool = True) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_key_value_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.use_sdpa = use_sdpa

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)

        self.q_norm = MiniRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = MiniRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        return_attn_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        k = repeat_kv(k, self.num_key_value_groups)
        v = repeat_kv(v, self.num_key_value_groups)

        if self.use_sdpa and not return_attn_weights:
            dropout_p = self.attention_dropout if self.training else 0.0
            attn_output = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=dropout_p,
                is_causal=True,
                scale=self.scaling,
            )
            attn_weights = None
        else:
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scaling
            causal_mask = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=attn_scores.device, dtype=attn_scores.dtype),
                diagonal=1,
            )
            attn_scores = attn_scores + causal_mask

            attn_weights = F.softmax(attn_scores, dim=-1, dtype=torch.float32).to(q.dtype)
            if self.attention_dropout > 0.0 and self.training:
                attn_weights = F.dropout(attn_weights, p=self.attention_dropout, training=True)

            attn_output = torch.matmul(attn_weights, v)

        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.num_heads * self.head_dim)
        out = self.o_proj(attn_output)
        return out, (attn_weights if return_attn_weights else None)


class MiniQwen3MLP(nn.Module):
    """SwiGLU feed-forward network matching `Qwen3MLP`."""

    def __init__(self, config: Qwen3StudentConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MiniQwen3DecoderLayer(nn.Module):
    """Single Pre-Norm Transformer decoder layer."""

    def __init__(self, config: Qwen3StudentConfig) -> None:
        super().__init__()
        self.input_layernorm = MiniRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = MiniQwen3Attention(config)
        self.post_attention_layernorm = MiniRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = MiniQwen3MLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        residual = hidden_states
        attn_out, _ = self.self_attn(self.input_layernorm(hidden_states), position_embeddings)
        hidden_states = residual + attn_out

        residual = hidden_states
        hidden_states = residual + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class MiniQwen3Model(nn.Module):
    """Backbone matching `transformers.Qwen3Model` parameter names 1-to-1."""

    def __init__(self, config: Qwen3StudentConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([MiniQwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = MiniRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = MiniRotaryEmbedding(head_dim=config.head_dim, rope_theta=config.rope_theta)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        if seq_len > self.config.max_position_embeddings:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_position_embeddings={self.config.max_position_embeddings}"
            )

        hidden_states = self.embed_tokens(input_ids)
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for layer in self.layers:
            hidden_states = layer(hidden_states, position_embeddings)

        return self.norm(hidden_states)


class MiniQwen3ForCausalLM(nn.Module):
    """Causal language model matching `transformers.Qwen3ForCausalLM` state_dict keys 1-to-1."""

    def __init__(self, config: Qwen3StudentConfig | Mapping[str, Any]) -> None:
        super().__init__()
        if not isinstance(config, Qwen3StudentConfig):
            config = Qwen3StudentConfig.from_dict(config)
        self.config = config
        self.model = MiniQwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden_states = self.model(input_ids)
        logits = self.lm_head(hidden_states)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
        return logits, loss

    def count_parameters(self) -> dict[str, int]:
        total_unique = sum(p.numel() for p in self.parameters())
        embed_params = self.model.embed_tokens.weight.numel()
        non_embed = total_unique - embed_params
        return {
            "total_unique_params": total_unique,
            "embed_params": embed_params,
            "transformer_body_params": non_embed,
        }

    def export_to_hf_qwen3(self):
        """Export current weights into a `transformers.Qwen3ForCausalLM` instance."""
        from transformers import Qwen3ForCausalLM

        ref_param = self.model.embed_tokens.weight
        hf_model = Qwen3ForCausalLM(self.config.to_hf_config()).to(
            device=ref_param.device,
            dtype=ref_param.dtype,
        )
        hf_model.load_state_dict(self.state_dict(), strict=True)
        if self.config.tie_word_embeddings:
            hf_model.tie_weights()
        return hf_model

    def save_hf_pretrained(self, save_dir: str | Path, tokenizer: Any | None = None) -> Path:
        """Save weights in Hugging Face `safetensors` + `config.json` format."""
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        hf_model = self.export_to_hf_qwen3()
        hf_model.save_pretrained(out_dir, safe_serialization=True)
        if tokenizer is not None:
            tokenizer.save_pretrained(out_dir)
        return out_dir

    @torch.inference_mode()
    def collect_attention_weights(self, input_ids: torch.Tensor) -> list[torch.Tensor]:
        """Run an eager forward pass and return per-layer attention matrices `[B, H_q, T, T]`."""
        bsz, seq_len = input_ids.shape
        if seq_len > self.config.max_position_embeddings:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_position_embeddings={self.config.max_position_embeddings}"
            )
        hidden_states = self.model.embed_tokens(input_ids)
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        position_embeddings = self.model.rotary_emb(hidden_states, position_ids)

        all_weights: list[torch.Tensor] = []
        for layer in self.model.layers:
            residual = hidden_states
            attn_out, attn_w = layer.self_attn(
                layer.input_layernorm(hidden_states),
                position_embeddings,
                return_attn_weights=True,
            )
            assert attn_w is not None
            all_weights.append(attn_w.detach().cpu())
            hidden_states = residual + attn_out
            residual = hidden_states
            hidden_states = residual + layer.mlp(layer.post_attention_layernorm(hidden_states))
        return all_weights
