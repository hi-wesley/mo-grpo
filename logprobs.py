from typing import Tuple

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel


def compute_response_logprobs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lens: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute log p(response | prompt) for each sequence.

    input_ids: [N, L]
    attention_mask: [N, L] (1 for real tokens, 0 for pad)
    prompt_lens: [N] (number of tokens in prompt for each sequence)

    Returns:
      - logprobs: [N] (sum of log probs of response tokens)
      - lengths: [N] (number of response tokens)
    """
    device = input_ids.device
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits  # [N, L, V]
    log_probs = F.log_softmax(logits, dim=-1)

    # shift for next-token prediction
    shift_log_probs = log_probs[:, :-1, :]          # [N, L-1, V]
    shift_input_ids = input_ids[:, 1:]              # [N, L-1]
    shift_attn = attention_mask[:, 1:]              # [N, L-1]

    N, Lm1 = shift_input_ids.shape

    seq_lens = attention_mask.sum(dim=1)  # [N]
    # mask positions corresponding to response tokens
    token_mask = torch.zeros((N, Lm1), dtype=torch.bool, device=device)

    for i in range(N):
        pl = int(prompt_lens[i].item())
        sl = int(seq_lens[i].item())
        # tokens at positions [pl .. sl-1] are response tokens
        # in shifted indices (0..L-2) that corresponds to [pl-1 .. sl-2]
        start = max(pl - 1, 0)
        end = max(sl - 2, -1)  # inclusive
        if end >= start:
            token_mask[i, start : end + 1] = True

    # also mask out padding
    token_mask = token_mask & (shift_attn.bool())

    # gather log probs of the actual tokens
    gathered = shift_log_probs.gather(
        dim=-1, index=shift_input_ids.unsqueeze(-1)
    ).squeeze(-1)  # [N, L-1]

    # sum over response tokens only
    lengths = token_mask.sum(dim=1)       # [N]
    logprobs = (gathered * token_mask).sum(dim=1)  # [N]

    return logprobs, lengths
