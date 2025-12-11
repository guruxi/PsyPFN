#  Copyright (c) Prior Labs GmbH 2025.

# TODO: Seems like there's a lot in this file that is over-parametrized for regular
# usage. Could likely just remove it.
from __future__ import annotations

import functools
import math
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from torch import nn
from torch.nn.modules.transformer import Module, Tensor
import torch.nn.functional as F

from tabpfn.model.attention.full_attention import MultiHeadAttention
from tabpfn.model.memory import support_save_peak_mem_factor
from tabpfn.model.mlp import MLP

if TYPE_CHECKING:
    from tabpfn.model.attention import Attention
    from tabpfn.model.config import ModelConfig

if TYPE_CHECKING:
    from tabpfn.model.config import ModelConfig

HIDDEN_SIZE_LIMIT = 512
MLP_SAVE_PEAK_MEM_FACTOR = 32

from transformers import PretrainedConfig
from transformers.activations import ACT2FN

class MoEConfig(PretrainedConfig):
    model_type = "minimind"

    def __init__(
            self,
            dropout: float = 0.0,
            bos_token_id: int = 1,
            eos_token_id: int = 2,
            hidden_act: str = 'silu',
            hidden_size: int = 192,
            intermediate_size: int = None,
            max_position_embeddings: int = 32768,
            num_attention_heads: int = 8,
            num_hidden_layers: int = 8,
            num_key_value_heads: int = 2,
            vocab_size: int = 6400,
            rms_norm_eps: float = 1e-05,
            rope_theta: int = 1000000.0,
            flash_attn: bool = True,
            ####################################################
            # Here are the specific configurations of MOE
            # When use_moe is false, the following is invalid
            ####################################################
            use_moe: bool = False,
            num_experts_per_tok: int = 2,
            n_routed_experts: int = 4,
            n_shared_experts: int = 1,
            scoring_func: str = 'softmax',
            aux_loss_alpha: float = 0.1,
            seq_aux: bool = True,
            norm_topk_prob: bool = True,
            **kwargs
    ):
        super().__init__(**kwargs)
        self.dropout = dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.flash_attn = flash_attn
        ####################################################
        # Here are the specific configurations of MOE
        # When use_moe is false, the following is invalid
        ####################################################
        self.use_moe = use_moe
        self.num_experts_per_tok = num_experts_per_tok  # 每个token选择的专家数量
        self.n_routed_experts = n_routed_experts  # 总的专家数量
        self.n_shared_experts = n_shared_experts  # 共享专家
        self.scoring_func = scoring_func  # 评分函数，默认为'softmax'
        self.aux_loss_alpha = aux_loss_alpha  # 辅助损失的alpha参数
        self.seq_aux = seq_aux  # 是否在序列级别上计算辅助损失
        self.norm_topk_prob = norm_topk_prob  # 是否标准化top-k概率

class MoEGate(nn.Module):
    def __init__(self, config: MoEConfig):
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts

        self.scoring_func = config.scoring_func
        self.alpha = config.aux_loss_alpha
        self.seq_aux = config.seq_aux

        self.norm_topk_prob = config.norm_topk_prob
        self.gating_dim = config.hidden_size
        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, self.gating_dim)))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        import torch.nn.init as init
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, hidden_states):
        bsz, seq_len, h = hidden_states.shape
        hidden_states = hidden_states.view(-1, h)
        logits = F.linear(hidden_states, self.weight, None)
        if self.scoring_func == 'softmax':
            scores = logits.softmax(dim=-1)
        else:
            raise NotImplementedError(f'insupportable scoring function for MoE gating: {self.scoring_func}')

        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)

        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator

        scores_for_aux = scores
        aux_topk = self.top_k
        topk_idx_for_aux_loss = topk_idx.view(bsz, -1)
        if self.seq_aux:
            scores_for_seq_aux = scores_for_aux.view(bsz, seq_len, -1)
            ce = torch.zeros(bsz, self.n_routed_experts, device=hidden_states.device)
            ce.scatter_add_(1, topk_idx_for_aux_loss,
                                torch.ones(bsz, seq_len * aux_topk, device=hidden_states.device)).div_(
                seq_len * aux_topk / self.n_routed_experts)
            aux_loss = (ce * scores_for_seq_aux.mean(dim=1)).sum(dim=1).mean() * self.alpha
        else:
            mask_ce = F.one_hot(topk_idx_for_aux_loss.view(-1), num_classes=self.n_routed_experts)
            ce = mask_ce.float().mean(0)
            Pi = scores_for_aux.mean(0)
            fi = ce * self.n_routed_experts
            aux_loss = (Pi * fi).sum() * self.alpha

        return topk_idx, topk_weight, aux_loss


class MOEFeedForward(nn.Module):
    def __init__(self, config: MoEConfig, mlp_config):
        super().__init__()
        self.config = config

        self.experts = nn.ModuleList([
            MLP(**mlp_config) for _ in range(config.n_routed_experts)
        ])

        self.gate = MoEGate(config)

        self.has_shared = config.n_shared_experts > 0
        if self.has_shared:
            self.shared_experts = nn.ModuleList([
                MLP(**mlp_config) for _ in range(config.n_shared_experts)
            ])

        self.aux_loss = None  # default value

    def forward(
        self,
        x: torch.Tensor,
        *,
        add_input,
        allow_inplace,
        save_peak_mem_factor
    ):

        assert x.shape[0] == 1
        """
        X_shape: Batchsize, Length, Num_each_row, Feat
        """
        input_shape = x.shape
        B, L, Feats, Dim = input_shape
        x = x.view(B, L * Feats, Dim)

        topk_idx, topk_weight, aux_loss = self.gate(x)


        x = x.view(-1, Dim)

        num_tokens, model_dim = x.shape
        k = self.config.num_experts_per_tok

        flat_topk_idx = topk_idx.view(-1)
        expanded_x = x.repeat_interleave(k, dim=0)

        # 初始化结果张量
        output = torch.zeros_like(expanded_x)

        # 每个 expert 分别处理自己负责的 token
        for i, expert in enumerate(self.experts):
            mask = flat_topk_idx == i
            if mask.any():
                x_expert = expanded_x[mask]
                output[mask] = expert(
                    x_expert,
                )

        # 加权平均 top-k expert 输出
        output = output.view(num_tokens, k, model_dim)
        topk_weight = topk_weight.unsqueeze(-1)  # (B*T, K, 1)
        y = (output * topk_weight).sum(dim=1)  # (B*T, D)

        # Shared Experts (直接加到结果上)
        if self.has_shared:
            shared_out = sum(
                expert(
                    x,
                    add_input=False,
                    allow_inplace=False,
                    save_peak_mem_factor=None,
                )
                for expert in self.shared_experts
            )
            y = y + shared_out

        # Optional residual
        if add_input:
            if allow_inplace:
                y += x
            else:
                y = y + x

        return y.view(*input_shape), aux_loss


import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SoftMoEGate(nn.Module):
    def __init__(self, config: MoEConfig):
        super().__init__()
        self.config = config
        self.n_experts = config.n_routed_experts  # 专家总数 n
        self.n_slots_per_expert = config.num_experts_per_tok  # 论文中 p, 每个专家处理的槽数
        self.total_slots = self.n_experts * self.n_slots_per_expert  # 总槽数 (n * p)

        self.gating_dim = config.hidden_size
        # 论文中的参数矩阵 Φ ∈ R^(d x (n·p))
        self.weight = nn.Parameter(torch.empty((self.gating_dim, self.total_slots)))
        self.reset_parameters()

        # 论文第2.3节提到的归一化，用于稳定大 d 时的 softmax
        self.normalize_gating_inputs = True  # 可选配置

    def reset_parameters(self) -> None:
        # 使用 Kaiming 初始化
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, hidden_states):
        B, L, D = hidden_states.shape
        x = hidden_states  # (B, L, D)

        # 归一化输入
        if self.normalize_gating_inputs:
            x_normalized = F.normalize(x, p=2, dim=-1)  # (B, L, D)
            weight_norm = F.normalize(self.weight, p=2, dim=0)  # (D, total_slots)
            scale = math.sqrt(D)
            logits = scale * torch.einsum('BLD, Dp -> BLp', x_normalized, weight_norm)  # (B, L, total_slots)
        else:
            logits = torch.einsum('BLD, Dp -> BLp', x, self.weight)  # (B, L, total_slots)

        # 计算 dispatch weights D: 在 token 维度 (L) 上 softmax
        dispatch_weights = logits.softmax(dim=1)  # (B, L, total_slots)

        # 计算 combine weights C: 在 slot 维度 (p) 上 softmax
        combine_weights = logits.softmax(dim=2)  # (B, L, total_slots)

        aux_loss = torch.tensor(0.0, device=hidden_states.device)

        return dispatch_weights, combine_weights, aux_loss


class SoftMoEFeedForward(nn.Module):
    def __init__(self, config: MoEConfig, mlp_config):
        super().__init__()
        self.config = config
        self.n_experts = config.n_routed_experts
        self.n_slots_per_expert = config.num_experts_per_tok
        self.total_slots = self.n_experts * self.n_slots_per_expert

        # 创建专家列表
        self.experts = nn.ModuleList([
            MLP(**mlp_config) for _ in range(self.n_experts)
        ])

        # 使用 SoftMoEGate
        self.gate = SoftMoEGate(config)

        # SoftMoE 通常不使用 shared experts，但为了接口兼容，可以保留
        self.has_shared = config.n_shared_experts > 0
        if self.has_shared:
            self.shared_experts = nn.ModuleList([
                MLP(**mlp_config) for _ in range(config.n_shared_experts)
            ])

        self.aux_loss = None

    def forward(
        self,
        x: torch.Tensor,
        *,
        add_input,
        allow_inplace,
        save_peak_mem_factor
    ):
        input_shape = x.shape
        B, L, Feats, D = input_shape
        x = x.view(L, Feats, D)

        B, L, D = x.shape
        original_shape = x.shape  # 用于最后恢复形状

        # 1. 通过门控网络获取混合权重
        dispatch_weights, combine_weights, aux_loss = self.gate(x)  # x 是 (B, L, D)

        # 2. 创建输入槽 X̃ = D^T * X (论文公式 1)
        # dispatch_weights: (B, L, total_slots) -> transpose(1,2) -> (B, total_slots, L)
        # x: (B, L, D)
        # 结果 input_slots: (B, total_slots, D)
        input_slots = torch.einsum('BpL, BLD -> BpD', dispatch_weights.transpose(1, 2), x)

        # 3. 专家处理
        # 将 input_slots 按专家分组: (B, total_slots, D) -> (B, n_experts, n_slots_per_expert, D)
        input_slots = input_slots.view(B, self.n_experts, self.n_slots_per_expert, D)

        # 初始化输出槽
        output_slots = torch.zeros_like(input_slots)  # (B, n_experts, n_slots_per_expert, D)

        # 每个专家独立处理其对应的槽
        for expert_idx, expert in enumerate(self.experts):
            expert_input = input_slots[:, expert_idx, :, :]  # (B, n_slots_per_expert, D)
            expert_output = expert(expert_input)             # (B, n_slots_per_expert, D)
            output_slots[:, expert_idx, :, :] = expert_output

        # 将输出槽展平: (B, n_experts, n_slots_per_expert, D) -> (B, total_slots, D)
        output_slots_flat = output_slots.view(B, self.total_slots, D)

        # 4. 生成最终输出 Y = C * Ỹ (论文公式 2)
        # combine_weights: (B, L, total_slots)
        # output_slots_flat: (B, total_slots, D)
        # 结果 y: (B, L, D)
        y = torch.einsum('BLp, BpD -> BLD', combine_weights, output_slots_flat)

        # 5. 处理 shared experts (如果存在)
        if self.has_shared:
            # 注意：这里的 x 仍然是 (B, L, D)
            shared_out = sum(
                shared_expert(
                    x,
                    add_input=False,
                    allow_inplace=False,
                    save_peak_mem_factor=None,
                )
                for shared_expert in self.shared_experts
            )
            y = y + shared_out

        # 6. 可选的残差连接
        if add_input:
            if allow_inplace:
                y += x
            else:
                y = y + x

        # 如果原始形状不是 (B, L, D)，需要在这里恢复
        # 例如，如果原始是 (B, L, Feats, D_internal)，且 D_internal * Feats == D
        # 则 y = y.view(*original_shape)
        # 但在这个实现中，我们假设输出也是 (B, L, D)
        # y = y.view(*original_shape) # 视情况而定
        y = y.unsqueeze(0)

        return y, aux_loss


class LayerNorm(torch.nn.LayerNorm):
    """Custom LayerNorm module that supports saving peak memory factor.

    This module extends the PyTorch LayerNorm implementation to handle FP16 inputs
    efficiently and support saving peak memory factor.

    Args:
        *args: Positional arguments passed to the base LayerNorm class.
        **kwargs: Keyword arguments passed to the base LayerNorm class.
    """

    # TODO: Not sure why this needs to be wrapped with functools.wraps
    @functools.wraps(torch.nn.LayerNorm.__init__)  # type: ignore
    def __init__(self, *args: Any, **kwargs: Any):  # type: ignore
        super().__init__(*args, **kwargs)

    @support_save_peak_mem_factor  # type: ignore
    def _compute(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the layer normalization.

        If the input is FP16 and the normalized shape is less than 512, the computation
        is forced to be in FP16 to improve performance.

        Args:
            x: The input tensor.

        Returns:
            The layer normalized tensor.
        """
        # this if statement has the following function:
        # torch.amp.autocast wants to run layer_norm in fp32
        # but that has very bad effects for our performance (up to 2x slower)
        # thus we force fp16, if the input to the module is fp16, which is the case
        # if autocast is used.
        # WARNING: this could lead to instabilities for higher hidden sizes (> 512),
        # thus we only do this for smaller hidden sizes

        if x.dtype == torch.float16 and sum(self.normalized_shape) < HIDDEN_SIZE_LIMIT:
            with torch.amp.autocast("cuda" if x.is_cuda else "cpu", enabled=False):
                return super().forward(x)

        return super().forward(x)

    def forward(
        self,
        input: torch.Tensor,
        *,
        allow_inplace: bool = False,
        save_peak_mem_factor: int | None = None,
    ) -> torch.Tensor:
        """Perform layer normalization on the input tensor.

        Args:
            input: The input tensor.
            allow_inplace: Whether to allow in-place operations. Default is False.
            save_peak_mem_factor: The factor to save peak memory. Default is None.

        Returns:
            The layer normalized tensor.
        """
        x = input
        input_shape = x.shape

        x = x.reshape(-1, *self.normalized_shape)
        x = self._compute(
            x,
            allow_inplace=allow_inplace,
            save_peak_mem_factor=save_peak_mem_factor,
        )
        return x.reshape(input_shape)


class PerFeatureEncoderLayerMoE(Module):
    """Transformer encoder layer that processes each feature block separately.

    This layer consists of multi-head attention between features, multi-head
    attention between items, and feedforward neural networks (MLPs).

    It supports various configurations and optimization options.

    Args:
        dim_feedforward: The dimensionality of the feedforward network.
        activation: The activation function to use in the MLPs.
        layer_norm_eps: The epsilon value for layer normalization.
        pre_norm:
            Whether to apply layer normalization before or after the attention
            and MLPs.
        device: The device to use for the layer parameters.
        dtype: The data type to use for the layer parameters.
        second_mlp: Whether to include a second MLP in the layer.
        layer_norm_with_elementwise_affine:
            Whether to use elementwise affine parameters in layer normalization.
        zero_init: Whether to initialize the output of the MLPs to zero.
        save_peak_mem_factor:
            The factor to save peak memory, only effective with post-norm.
        attention_between_features: Whether to apply attention between feature blocks.
        d_k:
            The dimensionality of the query and key vectors.
            Default is (config.emsize // config.nhead).
        d_v:
            The dimensionality of the value vectors.
            Default is (config.emsize // config.nhead).
        precomputed_kv: Precomputed key-value pairs for attention.
    """

    __constants__: ClassVar = ["batch_first"]

    def __init__(  # noqa: PLR0913
        self,
        *,
        config: ModelConfig,
        dim_feedforward: int,
        activation: str = "relu",
        layer_norm_eps: float = 1e-5,
        pre_norm: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        second_mlp: bool = False,
        layer_norm_with_elementwise_affine: bool = False,
        zero_init: bool = False,
        save_peak_mem_factor: int | None = None,
        attention_between_features: bool = True,
        d_k: int | None = None,
        d_v: int | None = None,
        precomputed_kv: None | torch.Tensor | tuple[torch.Tensor, torch.Tensor] = None,
    ) -> None:
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        assert config.emsize % config.nhead == 0 or (
            d_k is not None and d_v is not None
        )
        if (
            config.multiquery_item_attention_for_test_set
            and config.multiquery_item_attention
        ):
            raise ValueError(
                "Cannot use both multiquery_item_attention_for_test_set"
                "and multiquery_item_attention",
            )
        if (
            config.two_sets_of_queries
            and not config.multiquery_item_attention_for_test_set
        ):
            raise ValueError(
                "two_sets_of_queries requires multiquery_item_attention_for_test_set",
            )

        if d_k is None:
            d_k = config.emsize // config.nhead
        if d_v is None:
            d_v = config.emsize // config.nhead

        self.self_attn_between_features: Attention | None = None
        if attention_between_features:
            self.self_attn_between_features = _get_feature_attn_constructor(config)(
                d_k=d_k,
                d_v=d_v,
                device=device,
                config=config,
                dtype=dtype,
                initialize_output_to_zero=zero_init,
            )

        if isinstance(precomputed_kv, tuple):
            precomputed_k, precomputed_v = precomputed_kv
            precomputed_kv = None
        else:
            precomputed_k = precomputed_v = None

        self.self_attn_between_items = _get_item_attn_constructor(config)(
            d_k=d_k,
            d_v=d_v,
            device=device,
            dtype=dtype,
            config=config,
            share_kv_across_n_heads=config.nhead
            if config.multiquery_item_attention
            else 1,
            initialize_output_to_zero=zero_init,
            precomputed_k=precomputed_k,
            precomputed_v=precomputed_v,
            precomputed_kv=precomputed_kv,
            two_sets_of_queries=(
                config.multiquery_item_attention_for_test_set
                and config.two_sets_of_queries
            ),
        )

        self.mlp = MLP(
            size=config.emsize,
            hidden_size=dim_feedforward,
            activation=activation,
            device=device,
            dtype=dtype,
            initialize_output_to_zero=zero_init,
            recompute=config.recompute_attn,
        )

        mlp_config = {
            "size": config.emsize,
            "hidden_size": dim_feedforward,
            "activation": activation,
            "device": device,
            "dtype": dtype,
            "initialize_output_to_zero": zero_init,
            "recompute": config.recompute_attn,
        }

        moe_config = MoEConfig()
        self.mlp = MOEFeedForward(moe_config, mlp_config)

        # Advancing_MOE: SoftMOE
        # self.mlp = SoftMoEFeedForward(moe_config, mlp_config)

        self.layer_norms = nn.ModuleList(
            [
                LayerNorm(
                    config.emsize,  # type: ignore
                    layer_norm_eps,
                    elementwise_affine=layer_norm_with_elementwise_affine,
                    **factory_kwargs,
                )
                for _ in range(4 if second_mlp else 3)
            ],
        )

        self.second_mlp: MLP | None = None
        if second_mlp:
            self.second_mlp = MLP(
                size=config.emsize,
                hidden_size=dim_feedforward,
                activation=activation,
                device=device,
                dtype=dtype,
                initialize_output_to_zero=zero_init,
                recompute=config.recompute_attn,
            )

        self.pre_norm = pre_norm
        self.save_peak_mem_factor = save_peak_mem_factor
        self.multiquery_item_attention_for_test_set = (
            config.multiquery_item_attention_for_test_set
        )
        self.two_sets_of_queries = config.two_sets_of_queries

    def __setstate__(self, state: dict[str, Any]) -> None:
        state.setdefault("save_peak_mem_factor", None)
        super().__setstate__(state)

    def forward(  # noqa: C901
        self,
        state: Tensor,
        single_eval_pos: int | None = None,
        *,
        cache_trainset_representation: bool = False,
        att_src: Tensor | None = None,
    ):
        """Pass the input through the encoder layer.

        Args:
            state:
                The transformer state passed as input to the layer of shape
                (batch_size, num_items, num_feature_blocks, d_model).
            single_eval_pos:
                The position from which on everything is treated as test
                set.
            cache_trainset_representation:
                Whether to cache the trainset representation.
                If single_eval_pos is set (> 0 and not None), create a cache of the
                trainset KV. This may require a lot of memory. Otherwise, use
                cached KV representations for inference.
            att_src:
                The tensor to attend to from the final layer of the encoder.
                It has a shape of
                (batch_size, num_train_items, num_feature_blocks, d_model).
                This does not work with multiquery_item_attention_for_test_set and
                cache_trainset_representation at this point.

        Returns:
            The transformer state passed through the encoder layer.
        """
        assert (
            len(state.shape) == 4
        ), "src must be of shape (batch_size, num_items, num feature blocks, d_model)"
        if single_eval_pos is None:
            single_eval_pos = 0

        save_peak_mem_factor = self.save_peak_mem_factor
        if cache_trainset_representation and not single_eval_pos:
            assert self.self_attn_between_items.has_cached_kv
            save_peak_mem_factor = None

        if att_src is not None:
            assert (
                not self.multiquery_item_attention_for_test_set
            ), "Not implemented yet."
            assert not cache_trainset_representation, "Not implemented yet."
            assert not single_eval_pos, (
                "single_eval_pos should not be set, as the train representation"
                " is in att_src"
            )

        if self.self_attn_between_features is None:
            assert not cache_trainset_representation, "Not implemented yet."
            assert state.shape[2] == 1, (
                f"One group architecture expects one feature group, "
                f"but got {state.shape[2]} feature groups."
            )

        def attn_between_features(x: torch.Tensor) -> torch.Tensor:
            assert self.self_attn_between_features is not None
            return self.self_attn_between_features(
                x,
                save_peak_mem_factor=save_peak_mem_factor,
                add_input=True,
                allow_inplace=True,
            )

        def attn_between_items(x: torch.Tensor) -> torch.Tensor:
            # we need to transpose as self attention always treats
            # dim -2 as the sequence dimension
            if self.multiquery_item_attention_for_test_set:
                if single_eval_pos < x.shape[1]:
                    new_x_test = self.self_attn_between_items(
                        x[:, single_eval_pos:].transpose(1, 2),
                        x[:, :single_eval_pos].transpose(1, 2)
                        if single_eval_pos
                        else None,
                        save_peak_mem_factor=save_peak_mem_factor,
                        cache_kv=False,
                        add_input=True,
                        allow_inplace=True,
                        use_cached_kv=not single_eval_pos,
                        reuse_first_head_kv=True,
                        use_second_set_of_queries=self.two_sets_of_queries,
                    ).transpose(1, 2)
                else:
                    new_x_test = None

                if single_eval_pos:
                    new_x_train = self.self_attn_between_items(
                        x[:, :single_eval_pos].transpose(1, 2),
                        x[:, :single_eval_pos].transpose(1, 2),
                        save_peak_mem_factor=save_peak_mem_factor,
                        cache_kv=cache_trainset_representation,
                        only_cache_first_head_kv=True,
                        add_input=True,
                        allow_inplace=True,
                        use_cached_kv=False,
                    ).transpose(1, 2)
                else:
                    new_x_train = None

                return torch.cat(
                    [x_ for x_ in [new_x_train, new_x_test] if x_ is not None],
                    dim=1,
                )

            attention_src_x = None
            if att_src is not None:
                attention_src_x = att_src.transpose(1, 2)
            elif single_eval_pos:
                attention_src_x = x[:, :single_eval_pos].transpose(1, 2)

            return self.self_attn_between_items(
                x.transpose(1, 2),
                attention_src_x,
                save_peak_mem_factor=save_peak_mem_factor,
                cache_kv=cache_trainset_representation and single_eval_pos,
                add_input=True,
                allow_inplace=True,
                use_cached_kv=cache_trainset_representation and not single_eval_pos,
            ).transpose(1, 2)

        mlp_save_peak_mem_factor = (
            save_peak_mem_factor * 8 if save_peak_mem_factor is not None else None
        )

        sublayers = []
        if self.self_attn_between_features is not None:
            sublayers.append(attn_between_features)
        else:
            assert state.shape[2] == 1, (
                "If there is no attention between features, the number of feature"
                " blocks must be 1."
            )

        sublayers += [
            attn_between_items,
            partial(
                self.mlp.__call__,
                save_peak_mem_factor=mlp_save_peak_mem_factor
                if (
                    mlp_save_peak_mem_factor is not None
                    and state.numel() // state.shape[-1] // mlp_save_peak_mem_factor
                )
                > 32
                else None,
                add_input=True,
                allow_inplace=True,
            ),
        ]

        if self.second_mlp is not None:
            sublayers.insert(
                1,
                partial(
                    self.second_mlp.__call__,
                    save_peak_mem_factor=mlp_save_peak_mem_factor,
                    add_input=True,
                    allow_inplace=True,
                ),
            )

        all_aux_loss = 0
        for sublayer, layer_norm in zip(sublayers, self.layer_norms):
            if self.pre_norm:
                raise AssertionError(
                    "Pre-norm implementation is wrong, as the residual should never"
                    " be layer normed here.",
                )
                state = layer_norm(
                    state,
                    allow_inplace=True,
                    save_peak_mem_factor=save_peak_mem_factor,
                )

            if isinstance(sublayer, functools.partial):
                state, aux_loss = sublayer(state)
                all_aux_loss += aux_loss
            else:
                state = sublayer(state)

            # all_aux_loss += aux_loss
            if not self.pre_norm:
                state = layer_norm(
                    state,
                    allow_inplace=True,
                    save_peak_mem_factor=save_peak_mem_factor,
                )

        return state, all_aux_loss

    def empty_trainset_representation_cache(self) -> None:
        """Empty the trainset representation cache."""
        self.self_attn_between_items.empty_kv_cache()

        # TODO: This could be None but this just ignored that fact here.
        assert self.self_attn_between_features is not None
        self.self_attn_between_features.empty_kv_cache()  # not necessary, just in case


def _get_feature_attn_constructor(config: ModelConfig) -> type[Attention]:
    if config.feature_attention_type == "full":
        return MultiHeadAttention
    raise ValueError(f"Unknown attention type: {config.feature_attention_type}")


def _get_item_attn_constructor(config: ModelConfig) -> type[Attention]:
    if config.item_attention_type == "full":
        return MultiHeadAttention
    raise ValueError(f"Unknown attention type: {config.item_attention_type}")
