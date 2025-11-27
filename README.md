# Machine Translation with MO-GRPO

This repository adapts the **Multi-Objective Group Relative Policy Optimization** algorithm
([paper](https://arxiv.org/abs/2509.22047)) to instruction-tuned decoder LLMs for
machine translation. A learnable policy model is optimized against three simultaneous
reward signals—BLEURT, readability, and a wrong-language penalty—using PPO-style
updates with a frozen reference policy for sampling.

## Highlights

- **Configurable MT fine-tuning** via `MTMOGRPOConfig`, covering models, dataset
  selection, prompt template, PPO hyperparameters, and logging.
- **Group-sampled rewards**: every prompt spawns `group_size` translations from the
  reference model, letting GRPO normalize multiple reward components per prompt.
- **Reward suite**: BLEURT scores for adequacy, jReadability/TRank scores for fluency,
  and a langdetect-based penalty to discourage responses in the wrong language.
- **Complete training+serving loop**: utilities for dataset loading, reward computation,
  log-prob evaluation, checkpointing, and an inference helper (`MTTranslator`) for
  using saved checkpoints.

## Repository layout

```
config.py                  MTMOGRPOConfig dataclass and defaults
data.py                    Dataset loader + prompt builder using Hugging Face datasets
mo_grpo.py                 Advantage computation for multi-objective GRPO
logprobs.py                Computes response-only log-probs for PPO/GRPO
rewards/                   BLEURT and readability reward wrappers
trainer.py                 MachineTranslationMOGRPOTrainer (core training loop)
train_mt_mogrpo.py         CLI entry point to launch training
serve.py                   MTTranslator helper for inference from checkpoints
requirements.txt           Python dependencies
BLEURT-20/                 Bundled BLEURT-20 checkpoint (default reward path)
checkpoints/               Example saved checkpoint (step-20) for reference
```

## Requirements & setup

1. **Environment**: Python 3.10+ with CUDA-capable GPU recommended for the default
   `meta-llama/Llama-3.2-3B-Instruct` model.
2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

3. **Hugging Face access**: make sure you have permission to download the chosen
   base model and datasets.
4. **BLEURT assets**: the repository already contains a `BLEURT-20/` directory (files
   copied from lucadiliello/BLEURT-20). If you prefer another checkpoint, update
   `BleurtScorer(checkpoint_path=...)` in `trainer.py`.

## Data pipeline

- `data.py` loads translation pairs from Hugging Face datasets using the values in
  `MTMOGRPOConfig` (dataset name/config/split and language column keys).
- Each source sentence is converted to a prompt through `config.prompt_template`.
- Batches emitted by `make_dataloader` contain prompt/reference lists ready for the
  trainer.

Change the dataset or prompt style by editing the relevant fields in the config object.

## Training workflow

`MachineTranslationMOGRPOTrainer` in `trainer.py` orchestrates the pipeline:

1. **Tokenizer and models**: loads the policy model and a frozen reference model,
   sharing the tokenizer (pad token defaults to EOS if missing).
2. **Group sampling** (`_sample_groups`): each prompt is tiled `group_size` times and
   sampled via `ref_policy.generate` to produce multiple candidate translations.
3. **Rewards**:
   - BLEURT scores via `rewards/BleurtScorer` (numpy output to torch tensor).
   - Readability scores from `ReadabilityScorer`: jReadability for Japanese targets,
     TRank (`trokhymovych/TRank_readability`) otherwise.
   - Language validity penalty computed with `langdetect`; wrong-language detections
     subtract `lang_penalty`.
4. **Multi-objective advantages**: `compute_mogrpo_advantages` normalizes each reward
   dimension per prompt group, applies optional weights, and sums across rewards.
5. **Policy optimization**:
   - `compute_response_logprobs` evaluates log p(response | prompt) for both policy
     and reference models, masking out prompt tokens.
   - PPO-style loss with clipping, scaled by response length, plus a KL penalty to
     discourage large deviations from the reference policy.
   - Optimizer is AdamW using hyperparameters from the config; gradients are norm-clipped.
6. **Logging and checkpoints**: running averages of rewards print every
   `log_every` steps, and checkpoints (model + tokenizer + config snapshot) are written
   to `output_dir/step-{k}/` every `save_every` steps (see `checkpoints/mt-mogrpo/step-20`
   for layout).

### Launching training

`train_mt_mogrpo.py` demonstrates the canonical entry point:

```bash
python train_mt_mogrpo.py
```

Edit the `MTMOGRPOConfig` arguments inside that file (or create your own script) to
switch languages, datasets, steps, or reward weights. The configuration defaults to
WMT14 English→Japanese with `group_size=8` and `max_train_steps=3000`.

## Serving / inference

`serve.py` defines `MTTranslator`, which loads a saved checkpoint directory and exposes
`translate(text, src_lang, tgt_lang, mode, max_new_tokens)`. Three prompt presets are
available:

- `default`: High-quality, easy-to-read translation.
- `high_readability`: Tailored for children / non-native speakers.
- `literal`: Conservatively mirrors source structure.

Example usage:

```bash
python serve.py  # uses checkpoints/mt-mogrpo/step-3000 by default inside the file
```

or embed in code:

```python
from serve import MTTranslator
translator = MTTranslator("checkpoints/mt-mogrpo/step-20", device="cuda")
print(translator.translate("Example input.", mode="high_readability"))
```

## Customizing rewards and objectives

- **BLEURT**: Replace `BLEURT-20/` with another BLEURT checkpoint or implement a new
  scorer in `rewards/bleurt_scorer.py`.
- **Readability**: Extend `ReadabilityScorer` to plug in other language-specific
  readability models.
- **Language penalty**: Adjust `cfg.lang_penalty` or override
  `_compute_lang_valid_reward` to use a classifier tailored to your target languages.
- **Reward weights**: supply a `reward_weights` dict in `MTMOGRPOConfig` to emphasize
  or down-weight specific signals.

## References

- **Algorithm**: [Multi-Objective Group Relative Policy Optimization](https://arxiv.org/abs/2509.22047)
- **BLEURT**: `google-research/bleurt` and `lucadiliello/BLEURT-20`
- **Readability models**: `jreadability` for Japanese; `trokhymovych/TRank_readability`
  for other languages
- **Language detection**: `langdetect`

Please credit the original authors when publishing results using this codebase.
