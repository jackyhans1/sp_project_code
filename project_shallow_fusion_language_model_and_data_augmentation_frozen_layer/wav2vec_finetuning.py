# pylint: disable=import-error, no-member
from __future__ import (absolute_import, division, print_function,
                         unicode_literals)

__author__ = "Chanwoo Kim(chanwcom@gmail.com)"

# Standard imports
import os
import torch

if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = torch.float8_e4m3fn

# Third-party imports
from transformers import AutoModelForCTC, TrainingArguments, Trainer
from transformers import AutoProcessor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union
import evaluate
import numpy as np
from jiwer import wer as jiwer_wer

# Custom imports
import sp_project_code.project_shallow_fusion_language_model_and_data_augmentation_frozen_layer.ctc_loss as ctc_loss
import sp_project_code.project_shallow_fusion_language_model_and_data_augmentation_frozen_layer.sample_util as sample_util

db_top_dir = os.environ.get("SP_DATA_DIR", "/scratch/x3397a22/sp_homework/data")
train_top_dir = os.path.join(db_top_dir, "libri_light/1h")
test_top_dir = os.path.join(db_top_dir, "test-clean")
project_top_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
output_dir = os.path.join(project_top_dir, "output")
processor = AutoProcessor.from_pretrained(
    os.environ.get("WAV2VEC_BASE_MODEL_DIR", "/scratch/x3397a22/sp_homework/models/wav2vec2-base")
)
speed_perturb_factors = os.environ.get("SPEED_PERTURB_FACTORS", "0.9,1.0,1.1")

train_dataset = sample_util.make_dataset(
    train_top_dir,
    speed_perturb_factors=speed_perturb_factors,
)
test_dataset = sample_util.make_dataset(test_top_dir)
print(f"Speed perturbation factors for training: {speed_perturb_factors}", flush=True)


def compute_metrics(pred) -> Dict[str, float]:
    """Compute word error rate (WER) between predictions and labels.

    This function decodes the model's predicted token IDs and ground truth
    label IDs into strings, replacing ignored label tokens with the padding
    token ID. Then it computes WER using the `evaluate` library.

    Args:
        pred: A prediction object with attributes:
            - predictions: logits or probabilities of shape
                (batch_size, seq_len, vocab_size).
            - label_ids: ground truth token IDs with padding replaced by -100.

    Returns:
        Dict[str, float]: Dictionary with WER under the key 'wer'.
    """
    pred_logits = pred.predictions
    pred_ids = np.argmax(pred_logits, axis=-1)

    # Replace -100 in labels with tokenizer pad token ID to enable decoding
    pred.label_ids[pred.label_ids == -100] = processor.tokenizer.pad_token_id

    pred_str = processor.batch_decode(pred_ids)
    label_str = processor.batch_decode(pred.label_ids, group_tokens=False)

    wer_score = jiwer_wer(label_str, pred_str)

    return {"wer": wer_score}


@dataclass
class DataCollatorCTCWithPadding:
    """Data collator that dynamically pads input values and labels for CTC training.

    This class pads the input audio features and the corresponding label sequences
    (token IDs) to the length of the longest element in the batch. It also replaces
    padding tokens in the labels with -100 to ensure they are ignored during the loss
    computation, as required by PyTorch's CTC loss implementation.

    Attributes:
        processor (AutoProcessor): The processor used for feature extraction and tokenization.
        padding (Union[bool, str]): Padding strategy. Defaults to "longest" to pad to the
            longest sequence in the batch.
    """

    processor: AutoProcessor
    padding: Union[bool, str] = "longest"

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        """Pad inputs and labels in a batch for model training.

        Args:
            features: A list of feature dictionaries, each containing:
                - "input_values": the audio features (list or tensor).
                - "labels": the tokenized label sequence.

        Returns:
            A dictionary with padded input tensors and labels ready for the model:
            - "input_values": Padded input audio feature tensor.
            - "labels": Padded label tensor with padding tokens replaced by -100.
        """
        # Separate the input audio features and label sequences from the batch.
        input_features = [{"input_values": feature["input_values"]} for feature in features]
        label_features = [{"input_ids": feature["labels"]} for feature in features]

        # Use the processor's pad method to pad input audio features to the same length.
        batch = self.processor.pad(
            input_features,
            padding=self.padding,
            return_tensors="pt",
            return_attention_mask=True
        )

        # Pad the label sequences separately using the processor's pad method.
        labels_batch = self.processor.pad(
            labels=label_features,
            padding=self.padding,
            return_tensors="pt"
        )

        # Replace padding tokens in labels with -100 so that the loss function ignores them.
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Add the processed labels to the batch dictionary.
        batch["labels"] = labels

        return batch

# Instantiate the data collator for CTC loss with padding support.
# It dynamically pads the inputs and labels in each batch to the longest
# sequence, enabling efficient batch processing without manual padding.
data_collator = DataCollatorCTCWithPadding(
    processor=processor,
    padding="longest"
)

# Load the pretrained Wav2Vec2 model with CTC (Connectionist Temporal Classification)
# head for speech recognition.
# - ctc_loss_reduction="mean" averages the CTC loss over the batch.
# - pad_token_id is set to the tokenizer's pad token to ensure correct masking.
model = AutoModelForCTC.from_pretrained(
    "facebook/wav2vec2-base",
    ctc_loss_reduction="mean",
    pad_token_id=processor.tokenizer.pad_token_id,
    local_files_only=True,
)
model.config.apply_spec_augment = True
model.config.mask_time_prob = float(os.environ.get("SPEC_AUGMENT_MASK_TIME_PROB", "0.05"))
model.config.mask_time_length = int(os.environ.get("SPEC_AUGMENT_MASK_TIME_LENGTH", "10"))
model.config.mask_feature_prob = float(os.environ.get("SPEC_AUGMENT_MASK_FEATURE_PROB", "0.05"))
model.config.mask_feature_length = int(os.environ.get("SPEC_AUGMENT_MASK_FEATURE_LENGTH", "10"))
print(
    "SpecAugment config: "
    f"mask_time_prob={model.config.mask_time_prob}, "
    f"mask_time_length={model.config.mask_time_length}, "
    f"mask_feature_prob={model.config.mask_feature_prob}, "
    f"mask_feature_length={model.config.mask_feature_length}",
    flush=True,
)


def freeze_wav2vec_layers(model):
    """Freeze selected lower wav2vec2 layers for small-data fine-tuning."""
    freeze_feature_encoder = os.environ.get("FREEZE_FEATURE_ENCODER", "1") == "1"
    freeze_encoder_layers = int(os.environ.get("FREEZE_ENCODER_LAYERS", "6"))

    if freeze_feature_encoder:
        if hasattr(model, "freeze_feature_encoder"):
            model.freeze_feature_encoder()
        else:
            for parameter in model.wav2vec2.feature_extractor.parameters():
                parameter.requires_grad = False

    encoder_layers = model.wav2vec2.encoder.layers
    if freeze_encoder_layers < 0 or freeze_encoder_layers > len(encoder_layers):
        raise ValueError(
            f"FREEZE_ENCODER_LAYERS must be between 0 and {len(encoder_layers)}, "
            f"got {freeze_encoder_layers}"
        )

    for layer_index, layer in enumerate(encoder_layers):
        if layer_index < freeze_encoder_layers:
            for parameter in layer.parameters():
                parameter.requires_grad = False

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(
        "Freeze config: "
        f"freeze_feature_encoder={freeze_feature_encoder}, "
        f"freeze_encoder_layers={freeze_encoder_layers}, "
        f"trainable_params={trainable_params}, "
        f"frozen_params={frozen_params}",
        flush=True,
    )


freeze_wav2vec_layers(model)

# Define the training arguments for the Hugging Face Trainer.
# These control training hyperparameters and runtime behavior:
training_args = TrainingArguments(
    # Directory to save model checkpoints and outputs.
    output_dir=output_dir,

    # Batch size per device (GPU/CPU) for training.
    per_device_train_batch_size=16,

    # Number of batches to accumulate gradients over before updating model weights.
    gradient_accumulation_steps=2,

    # Initial learning rate for the optimizer.
    learning_rate=1e-4,

    # Number of warmup steps to gradually increase learning rate at start.
    warmup_steps=500,

    # Total number of training steps.
    max_steps=2000,

    # Enable gradient checkpointing to reduce memory usage at the cost of extra compute.
    gradient_checkpointing=True,

    # Use mixed precision training (float16) to speed up training and reduce memory.
    fp16=True,

    # Performs evaluation every N steps (eval_strategy="steps").
    eval_strategy="steps",

    # Batch size per device during evaluation.
    per_device_eval_batch_size=24,

    # Number of workers for training/evaluation data loading.
    dataloader_num_workers=4,

    # Save model checkpoints every N steps.
    save_steps=2000,

    # Run evaluation every N steps during training.
    eval_steps=100,

    # Log training progress every N steps.
    logging_steps=25,

    # Load the best model (lowest WER) at the end of training automatically.
    load_best_model_at_end=True,

    # Metric to use for selecting the best model checkpoint.
    metric_for_best_model="wer",

    # Indicates that a lower metric score (WER) is better.
    greater_is_better=False,

    # Disable pushing model to the Hugging Face hub.
    push_to_hub=False,
)

class MyCtcTrainer(Trainer):
    """Custom Trainer to override loss computation with custom loss."""
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        with torch.device(inputs["input_values"].device.type):
            # Start of TODO
            target = inputs.pop("labels")
            outputs = model(**inputs)

            # TODO filled: derive CTC input and target lengths from the batch.
            input_lengths = inputs["attention_mask"].sum(-1)
            actual_model = model
            logits_lengths = actual_model._get_feat_extract_output_lengths(input_lengths)
            logits = outputs.logits
            target_lengths = torch.sum(target != -100, dim=-1)

            # Custom SHC Loss implementation
            loss = ctc_loss.CtcLoss.apply(
                target,
                target_lengths,
                logits.log_softmax(2),
                logits_lengths,
            ).mean()

        if return_outputs:
            return loss, outputs
        else:
            return loss

# Create the Trainer instance to handle training and evaluation.
# This ties together the model, datasets, tokenizer, data collator, and metrics.
trainer = MyCtcTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    processing_class=processor,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()
