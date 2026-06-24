# Wav2Vec2 ASR Final Project

This repository contains the final version of the Wav2Vec2 CTC speech
recognition project. The final system combines:

- pretrained KenLM shallow fusion
- SpecAugment
- speed perturbation
- partial layer freezing during fine-tuning

The code in this directory is self-contained at the project root. The previous
`step03/` layout has been flattened, so all runnable Python scripts now live in
the repository root.

## Directory Layout

| Path | Purpose |
|---|---|
| `wav2vec_finetuning.py` | Fine-tunes the acoustic model with data augmentation and frozen layers |
| `wav2vec_inference.py` | Runs greedy decoding and shallow fusion inference on `test-clean` and `test-other` |
| `sample_util.py` | WebDataset preprocessing and optional speed perturbation |
| `ctc_loss.py`, `ctc_loss_lib.py` | Custom CTC loss implementation |
| `evaluate_wer.py` | WER evaluation helper |
| `run_job.sbatch` | SLURM job script for training and inference |
| `resources/` | Vocabulary and pretrained language model assets |
| `tool/` | Dataset preparation utilities |
| `output/` | Training checkpoints and generated inference results |

## Data

The code expects the following local dataset paths:

| Split | Path |
|---|---|
| Training | `/scratch/x3397a22/sp_homework/data/libri_light/1h` |
| Test clean | `/scratch/x3397a22/sp_homework/data/test-clean` |
| Test other | `/scratch/x3397a22/sp_homework/data/test-other` |

These paths can be overridden with `SP_DATA_DIR` if needed.

## Final Model

The final model is trained from `facebook/wav2vec2-base` with:

- CTC objective
- SpecAugment
- speed perturbation factors `0.9,1.0,1.1`
- frozen Wav2Vec2 feature encoder
- frozen Transformer encoder layers `0-5`
- trainable upper encoder layers `6-11`
- trainable CTC head

The language model side uses pretrained LibriSpeech KenLM 4-gram shallow
fusion through `pyctcdecode`.

## Shallow Fusion

The decoder uses:

- `alpha = 0.5`
- `beta = 1.5`
- `beam width = 100`
- `beam prune logp = -20.0`
- `token min logp = -20.0`

The pretrained LM files are stored under:

```text
resources/pretrained_lm/
```

## Augmentation

SpecAugment settings:

- `mask_time_prob = 0.05`
- `mask_time_length = 10`
- `mask_feature_prob = 0.05`
- `mask_feature_length = 10`

Speed perturbation is applied only to the training set.

## Inference

Inference is run separately on `test-clean` and `test-other`. The outputs are
written to:

- `output/test-clean_result_shallow_fusion.txt`
- `output/test-other_result_shallow_fusion.txt`

The logs report both greedy WER and shallow fusion WER for each split.

## Reported Results

From the final experiment log:

| Dataset | Greedy WER | Shallow Fusion WER |
|---|---:|---:|
| test-clean | 0.260994 | 0.178237 |
| test-other | 0.335804 | 0.249947 |

## How to Run

```bash
cd /scratch/x3397a22/sp_project_code/project_shallow_fusion_language_model_and_data_augmentation_frozen_layer
sbatch run_job.sbatch
```

The script assumes the `py3_10_hf` conda environment and an H200 SLURM
partition configuration similar to the one used during experimentation.

## Notes

Large generated artifacts are not meant to be committed to GitHub. Keep the
repository source-focused and exclude checkpoints, logs, and cached models.

