# MO-GRPO for Machine Translation

This repo reproduces the multi-objective GRPO training recipe described in
[Multi-Objective Group Relative Policy Optimization](https://arxiv.org/abs/2509.22047)
and adapts it to machine translation. A base instruction-tuned decoder LLM (default:
`meta-llama/Llama-3.2-3B-Instruct`) is fine-tuned against three reward signals:

* **BLEURT** for translation fidelity
* **Readability** (jReadability for Japanese, TRank readability otherwise)
* **Language validity** penalty when the answer is detected in the wrong language

The trainer forms groups of sampled translations per prompt (GRPO), normalizes every
reward within the group, and updates the policy with a PPO-style objective that
encourages outputs that score well on all rewards simultaneously.

## Repository structure

```
config.py                 Training hyperparameters (model, data, rewards, logging)
data.py                   Dataset loading and prompt construction
logprobs.py               Helper for computing response log-probabilities
mo_grpo.py                Advantage computation for multi-objective GRPO
rewards/                  BLEURT and readability reward implementations
trainer.py                MachineTranslationMOGRPOTrainer class (core training loop)
train_mt_mogrpo.py        CLI entry point for launching training
serve.py                  Utility for loading checkpoints and running inference
```

## Requirements

* Python 3.10+
* CUDA-capable GPU with enough memory for the selected model size
* Install Python deps:

```bash
pip install -r requirements.txt
```

Additional assets:

* Download a BLEURT checkpoint (e.g. [`BLEURT-20`](https://github.com/google-research/bleurt)) and point
  `BleurtScorer(checkpoint_path=...)` to it in `trainer.py`.
* If you target non-Japanese languages, the TRank readability scorer downloads
  `trokhymovych/TRank_readability` from Hugging Face automatically.

## Data

By default we fine-tune on `wmt14` (configurable). `MTMOGRPOConfig` accepts the
dataset name, config, split, and column names. To use another HF dataset, update
`dataset_name`, `dataset_config`, and the source/target column keys.

Each sample is converted into a translation prompt via `config.prompt_template`, e.g.:

```
Translate the following en into easily readable ja.
{source sentence here}
```

## Training

The simplest way to start training is to edit `train_mt_mogrpo.py` (or create your own
script) and run:

```bash
python train_mt_mogrpo.py
```

Important knobs inside `MTMOGRPOConfig`:

* `model_name` / `ref_model_name`: base policy and frozen reference LLMs
* `batch_size`, `group_size`: prompts per batch and number of samples per prompt (G)
* `reward_weights`: optional dict to reweight BLEURT/readability/lang penalty
* `lang_penalty`: negative reward added when `langdetect` suggests the wrong language
* `max_train_steps`, `log_every`, `save_every`: run length and logging cadence

During training the trainer:

1. Samples `group_size` completions per prompt from the frozen reference policy
2. Scores each completion with BLEURT, readability, and language validity
3. Normalizes rewards per prompt group and sums them into GRPO advantages
4. Computes response log-probs for both current and reference policies
5. Applies a PPO-style loss with clipping and a KL penalty, then updates the policy

Checkpoints are written to `config.output_dir/step-{n}/` and include both the policy
weights and tokenizer.

## Serving / evaluation

Use `serve.py` to load a trained checkpoint and generate translations with a few prompt
presets:

```bash
python serve.py  # edits inside the file choose ckpt dir and test prompt
```

Or import `MTTranslator` in your own code:

```python
from serve import MTTranslator

translator = MTTranslator("checkpoints/mt-mogrpo/step-3000", device="cuda")
print(translator.translate("Example sentence.", mode="high_readability"))
```

## Customizing rewards

* **BLEURT**: swap in another checkpoint or metric by editing `rewards/bleurt_scorer.py`.
* **Readability**: extend `ReadabilityScorer` if you need a different per-language
  readability estimator.
* **Language penalty**: adjust `lang_penalty` or replace `_compute_lang_valid_reward`
  in `trainer.py` with your own heuristic or classifier.

## Citation

If you use this repo, please cite the original MO-GRPO paper:

```
@article{mogrpo2025,
  title   = {Multi-Objective Group Relative Policy Optimization},
  author  = {Author et al.},
  journal = {arXiv preprint arXiv:2509.22047},
  year    = {2025}
}
```

And cite BLEURT, TRank/jReadability, or other external assets as appropriate.
