import math
import os
from dataclasses import asdict
from typing import Dict, List

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.nn.utils.rnn import pad_sequence
from tqdm.auto import tqdm
from langdetect import detect as lang_detect
from transformers import AutoTokenizer, AutoModelForCausalLM

from config import MTMOGRPOConfig
from data import make_dataloader, load_mt_dataset
from rewards import BleurtScorer, ReadabilityScorer
from mo_grpo import compute_mogrpo_advantages
from logprobs import compute_response_logprobs


class MachineTranslationMOGRPOTrainer:
    def __init__(self, cfg: MTMOGRPOConfig, device: str = "cuda"):
        self.cfg = cfg
        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        # Load models in float16 to save VRAM
        self.policy = AutoModelForCausalLM.from_pretrained(
            cfg.model_name,
            torch_dtype=torch.float16,
        ).to(device)

        # (Optional but helpful) save some memory in backprop
        self.policy.gradient_checkpointing_enable()

        self.ref_policy = AutoModelForCausalLM.from_pretrained(
            cfg.ref_model_name,
            torch_dtype=torch.float16,
        ).to(device)
        self.ref_policy.eval()
        for p in self.ref_policy.parameters():
            p.requires_grad = False

        self.optimizer = AdamW(
            self.policy.parameters(),
            lr=cfg.learning_rate,
            betas=(cfg.adam_beta1, cfg.adam_beta2),
            weight_decay=cfg.weight_decay,
        )

        # Data
        examples = load_mt_dataset(cfg)
        self.dataloader = make_dataloader(cfg, examples)
        self.iterator = iter(self.dataloader)

        # Rewards
        # Run BLEURT on CPU to save GPU memory
        self.bleurt = BleurtScorer(device="cpu")
        self.readability = ReadabilityScorer(cfg.target_lang, device=device)

        os.makedirs(cfg.output_dir, exist_ok=True)

    # ---------------------
    # Utility: language reward
    # ---------------------
    def _compute_lang_valid_reward(self, texts: List[str]) -> torch.Tensor:
        """
        0 if detected language matches target_lang, else -lang_penalty.
        Very similar in spirit to the langdetect-based penalty used in the paper. :contentReference[oaicite:16]{index=16}
        """
        target = self.cfg.target_lang.lower()
        scores = []
        for t in texts:
            try:
                detected = lang_detect(t)
            except Exception:
                detected = "unknown"
            if target.startswith("zh"):
                ok = detected.startswith("zh")
            else:
                ok = detected == target
            scores.append(0.0 if ok else -self.cfg.lang_penalty)
        return torch.tensor(scores, dtype=torch.float32, device=self.device)

    # ---------------------
    # Group sampling from reference policy
    # ---------------------
    def _sample_groups(self, prompts: List[str], references: List[str]):
        """
        Returns:
          - full_input_ids: [N, L]
          - full_attention_mask: [N, L]
          - prompt_lens: [N]
          - response_texts: List[str] of length N
          - ref_texts: List[str] of length N (reference for BLEURT)
        N = batch_size * group_size
        """
        G = self.cfg.group_size
        device = self.device

        all_input_ids = []
        all_attn = []
        all_prompt_lens = []
        all_responses: List[str] = []
        all_refs: List[str] = []

        for prompt, ref in zip(prompts, references):
            enc = self.tokenizer(
                prompt,
                return_tensors="pt",
                padding=False,
                truncation=True,
                max_length=512,
            )
            prompt_ids = enc["input_ids"].to(device)     # [1, Lp]
            prompt_attn = enc["attention_mask"].to(device)
            prompt_len = prompt_ids.shape[1]

            # tile prompt G times
            tiled_ids = prompt_ids.repeat(G, 1)         # [G, Lp]
            tiled_attn = prompt_attn.repeat(G, 1)

            gen = self.ref_policy.generate(
                input_ids=tiled_ids,
                attention_mask=tiled_attn,
                max_new_tokens=self.cfg.max_new_tokens,
                do_sample=True,
                top_p=self.cfg.top_p,
                top_k=self.cfg.top_k,
                temperature=self.cfg.temperature,
                pad_token_id=self.tokenizer.pad_token_id,
            )  # [G, L_total]

            # Build attention mask for generated sequences
            gen_attn = (gen != self.tokenizer.pad_token_id).long()

            for g in range(G):
                seq_ids = gen[g]
                seq_attn = gen_attn[g]

                # decode response only (exclude prompt tokens)
                resp_ids = seq_ids[prompt_len:]
                response_text = self.tokenizer.decode(
                    resp_ids, skip_special_tokens=True
                )

                all_input_ids.append(seq_ids)
                all_attn.append(seq_attn)
                all_prompt_lens.append(prompt_len)
                all_responses.append(response_text)
                all_refs.append(ref)

        # pad to same length
        padded_ids = pad_sequence(
            all_input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        padded_attn = pad_sequence(all_attn, batch_first=True, padding_value=0)
        prompt_lens = torch.tensor(all_prompt_lens, device=device, dtype=torch.long)

        return padded_ids, padded_attn, prompt_lens, all_responses, all_refs

    # ---------------------
    # Training loop
    # ---------------------
    def train(self):
        cfg = self.cfg
        total_steps = cfg.max_train_steps

        step = 0
        pbar = tqdm(total=total_steps, desc="Training MT MO-GRPO")

        while step < total_steps:
            try:
                batch = next(self.iterator)
            except StopIteration:
                self.iterator = iter(self.dataloader)
                batch = next(self.iterator)

            prompts: List[str] = batch["prompts"]
            references: List[str] = batch["references"]
            B = len(prompts)
            G = cfg.group_size
            K = 3  # BLEURT, readability, lang_valid

            # 1) Sample groups from reference policy
            (
                full_input_ids,
                full_attn,
                prompt_lens,
                responses,
                refs_flat,
            ) = self._sample_groups(prompts, references)
            full_input_ids = full_input_ids.to(self.device)
            full_attn = full_attn.to(self.device)

            N = full_input_ids.size(0)
            assert N == B * G

            # 2) Compute rewards for each of the N outputs
            bleurt_scores = self.bleurt.score(refs_flat, responses)  # np [N]
            bleurt_t = torch.tensor(
                bleurt_scores, dtype=torch.float32, device=self.device
            )

            readability_scores = self.readability.score(responses)  # np [N]
            readability_t = torch.tensor(
                readability_scores, dtype=torch.float32, device=self.device
            )

            lang_valid_t = self._compute_lang_valid_reward(responses)  # [N]

            # 3) Reshape rewards to [B, G, K]
            rewards = torch.stack(
                [bleurt_t, readability_t, lang_valid_t], dim=-1
            )  # [N, K]
            rewards = rewards.view(B, G, K)

            reward_keys = {0: "bleurt", 1: "readability", 2: "lang_valid"}

            # 4) Compute MO-GRPO advantages [B, G]
            advantages = compute_mogrpo_advantages(
                rewards,
                reward_keys=reward_keys,
                reward_weights=cfg.reward_weights,
            )  # [B, G]

            # 5) Compute logprobs from current and ref policies for these sequences
            # flatten to N dimension
            logp_policy, lengths = compute_response_logprobs(
                self.policy, full_input_ids, full_attn, prompt_lens
            )
            with torch.no_grad():
                logp_ref, _ = compute_response_logprobs(
                    self.ref_policy, full_input_ids, full_attn, prompt_lens
                )

            # safety: avoid zero lengths
            lengths = lengths.clamp_min(1)

            logp_policy_flat = logp_policy.view(-1)
            logp_ref_flat = logp_ref.view(-1)
            adv_flat = advantages.view(-1).detach()

            # 6) PPO-style objective with importance sampling
            log_ratio = logp_policy_flat - logp_ref_flat
            ratio = torch.exp(log_ratio)

            # clip
            clip_low = 1.0 - cfg.clip_range
            clip_high = 1.0 + cfg.clip_range
            clipped_ratio = torch.clamp(ratio, clip_low, clip_high)

            # per-sample policy gradient term (divide by response length)
            pg1 = ratio * adv_flat
            pg2 = clipped_ratio * adv_flat
            pg_loss = -torch.mean(torch.min(pg1, pg2) / lengths)

            # approximate KL penalty (sequence-level)
            kl = (logp_policy_flat - logp_ref_flat) / lengths
            kl_loss = kl.mean()

            loss = pg_loss + cfg.kl_beta * kl_loss

            # 7) Optimization step
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            self.optimizer.step()

            step += 1
            pbar.update(1)

            if step % cfg.log_every == 0:
                with torch.no_grad():
                    reward_means = rewards.view(N, K).mean(dim=0)
                print(
                    f"\nStep {step} | loss={loss.item():.4f} "
                    f"| pg={pg_loss.item():.4f} kl={kl_loss.item():.4f} "
                    f"| BLEURT={reward_means[0]:.4f} "
                    f"Read={reward_means[1]:.4f} Lang={reward_means[2]:.4f}"
                )

            if step % cfg.save_every == 0:
                self._save_checkpoint(step)

        pbar.close()
        self._save_checkpoint(step)

    def _save_checkpoint(self, step: int):
        """
        Save the HF model + tokenizer + our training config.

        IMPORTANT: do NOT overwrite the model's own config.json.
        We store our MO-GRPO training settings separately as
        training_config.json so AutoModelForCausalLM.from_pretrained
        can still recognize the checkpoint.
        """
        import json

        path = os.path.join(self.cfg.output_dir, f"step-{step}")
        os.makedirs(path, exist_ok=True)

        # Save model + tokenizer in the standard HF way
        self.policy.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

        # Save our RL training config under a different name
        with open(os.path.join(path, "training_config.json"), "w", encoding="utf-8") as f:
            json.dump(self.cfg.to_dict(), f, ensure_ascii=False, indent=2)

        print(f"Saved checkpoint to {path}")
