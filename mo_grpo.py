from typing import Dict, Optional

import torch


def compute_mogrpo_advantages(
    rewards: torch.Tensor,
    reward_keys: Dict[int, str],
    reward_weights: Optional[Dict[str, float]] = None,
    eps: float = 1e-6,
    normalize_adv_per_prompt: bool = True,
) -> torch.Tensor:
    """
    rewards: [B, G, K] - K reward components per group sample.
    reward_keys: mapping from reward index -> name ("bleurt", "readability", "lang_valid")
    reward_weights: optional per-name weight.
    returns: advantages [B, G]
    """

    B, G, K = rewards.shape
    device = rewards.device

    r = rewards.clone()

    if reward_weights is not None:
        w = torch.ones(1, 1, K, device=device)
        for i in range(K):
            name = reward_keys[i]
            if name in reward_weights:
                w[..., i] = reward_weights[name]
        r = r * w

    means = r.mean(dim=1, keepdim=True)                  # [B, 1, K]
    stds = r.std(dim=1, keepdim=True).clamp_min(eps)     # [B, 1, K]

    normed = (r - means) / stds                          # [B, G, K]
    adv = normed.sum(dim=-1)                             # [B, G]

    if normalize_adv_per_prompt:
        adv_mean = adv.mean(dim=1, keepdim=True)
        adv_std = adv.std(dim=1, keepdim=True).clamp_min(eps)
        adv = (adv - adv_mean) / adv_std

    return adv  # [B, G]
