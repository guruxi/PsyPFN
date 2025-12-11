import argparse
import logging
import random
import re

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def initialize_weights(size, method, std=0.02, mean=0):
    logger.info(f"Initializing weights: method={method}, std={std}, mean={mean}")
    if method == "torch_normal":
        return torch.normal(mean=mean, std=std, size=size)
    else:
        raise ValueError(f"Unknown initialization method: {method}")


def shuffle_and_partially_initialize(
    tensor, perm, target_size, is_down_proj, layer_idx, expert_idx, ffn_init_ratio
):
    if is_down_proj:
        original_size = tensor.size(1)
        logger.info(
            f"Layer {layer_idx}, Expert {expert_idx}, Down_proj: Original intermediate size: {original_size}"
        )
        # For down_proj (w2), shuffle columns
        shuffled = tensor.index_select(1, perm[:target_size])
        logger.info(
            f"Layer {layer_idx}, Expert {expert_idx}, Down_proj: Shuffled and resized to {shuffled.size(1)}"
        )
    else:
        original_size = tensor.size(0)
        logger.info(
            f"Layer {layer_idx}, Expert {expert_idx}, Gate_proj/Up_proj: Original intermediate size: {original_size}"
        )
        # For gate_proj (w1) and up_proj (w3), shuffle rows
        shuffled = tensor.index_select(0, perm[:target_size])
        logger.info(
            f"Layer {layer_idx}, Expert {expert_idx}, Gate_proj/Up_proj: Shuffled and resized to {shuffled.size(0)}"
        )
    init_size = int(target_size * ffn_init_ratio)
    logger.info(f"Initialization size: {init_size}")
    init_indices = torch.randperm(target_size)[:init_size]
    logger.info(f"Number of indices to initialize: {len(init_indices)}")
    if is_down_proj:
        init_part = shuffled[:, init_indices]
        logger.info(f"init_part shape for gate_proj/up_proj: {init_part.shape}")
        init_mean = init_part.mean().item()
        init_std = init_part.std().item()
        logger.info(f"down_proj stats - mean: {init_mean:g}, std: {init_std:g}")
        init_tensor = initialize_weights(
            (tensor.size(0), init_size),
            "torch_normal",
            std=init_std,
            mean=init_mean,
        ).to(dtype=torch.float)
        logger.info(f"Initialized tensor shape for down_proj: {init_tensor.shape}")
        shuffled[:, init_indices] = init_tensor
    else:
        init_part = shuffled[init_indices, :]
        logger.info(f"init_part shape for gate_proj/up_proj: {init_part.shape}")
        init_mean = init_part.mean().item()
        init_std = init_part.std().item()
        logger.info(f"down_proj stats - mean: {init_mean:g}, std: {init_std:g}")
        init_tensor = initialize_weights(
            (init_size, tensor.size(1)),
            "torch_normal",
            std=init_std,
            mean=init_mean,
        ).to(dtype=torch.float)
        logger.info(
            f"Initialized tensor shape for gate_proj/up_proj: {init_tensor.shape}"
        )
        shuffled[init_indices, :] = init_tensor

    logger.info(
        f"Layer {layer_idx}, Expert {expert_idx}, {'Down_proj' if is_down_proj else 'Gate_proj/Up_proj'}: "
        f"Original size: {original_size}, Target size: {target_size}, Initialized size: {init_size}"
    )
    logger.info(f"Permutation used: {perm[:10]}... (showing first 10 elements)")
    logger.info(f"Init indices: {init_indices[:10]}... (showing first 10 elements)")

    return shuffled