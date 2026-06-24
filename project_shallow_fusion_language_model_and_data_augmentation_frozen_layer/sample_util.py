# pylint: disable=import-error, no-member
from __future__ import (absolute_import, division, print_function,
                         unicode_literals)

__author__ = "Chanwoo Kim(chanwcom@gmail.com)"

# Standard library imports
import glob
import io
import os
import random
from typing import Dict

import torch

if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = torch.float8_e4m3fn

# Third-party imports
import torchaudio
import webdataset as wds
from transformers import AutoProcessor

# Define processor globally from a local model directory.
_MODEL_DIR = os.environ.get("WAV2VEC_BASE_MODEL_DIR", "/scratch/x3397a22/sp_homework/models/wav2vec2-base")
processor = AutoProcessor.from_pretrained(_MODEL_DIR)


def parse_speed_perturb_factors(speed_perturb_factors: str):
    return [
        float(factor)
        for factor in speed_perturb_factors.split(",")
        if factor.strip()
    ]


def apply_speed_perturbation(waveform: torch.Tensor, sample_rate: int, factor: float):
    """Apply speed perturbation while keeping the original sample rate."""
    if factor == 1.0:
        return waveform
    augmented = torchaudio.functional.resample(
        waveform,
        orig_freq=int(sample_rate * factor),
        new_freq=sample_rate,
    )
    return augmented


def preprocess_sample(
    sample: Dict,
    do_tokenization: bool=True,
    speed_perturb_factors=None,
) -> Dict:
    """Preprocess a single raw sample from the WebDataset.

    This function loads the waveform from the raw bytes using torchaudio,
    extracts features using the processor's feature extractor, and tokenizes
    the transcript text.

    Args:
        sample (Dict): A dictionary containing keys 'wav' (raw audio bytes)
            and 'txt' (transcript bytes).

    Returns:
        Dict: A dictionary with keys:
            - 'input_values': processed audio feature tensor.
            - 'labels': list of token IDs corresponding to the transcript.
    """
    waveform, sample_rate = torchaudio.load(io.BytesIO(sample["audio"]))
    if speed_perturb_factors:
        waveform = apply_speed_perturbation(
            waveform,
            sample_rate,
            random.choice(speed_perturb_factors),
        )
    input_values = processor.feature_extractor(
        waveform[0], sampling_rate=sample_rate
    ).input_values[0]

    # Processes text to handle both bytes and a string.
    if isinstance(sample["text"], bytes):
        text = sample["text"].decode("utf-8").strip()
    else:
        text = sample["text"].strip()

    if do_tokenization:
        labels = processor.tokenizer(text).input_ids
    else:
        labels = text

    return {"input_values": input_values, "labels": labels}


def make_dataset(
    data_dir: str,
    do_tokenization: bool=True,
    speed_perturb_factors: str=None,
) -> wds.WebDataset:
    """Create a WebDataset pipeline that loads and preprocesses data shards.

    It reads all shards named 'shard-*.tar' in the given directory,
    extracts 'wav' and 'txt' entries as tuples, converts them into dictionaries,
    and applies the preprocessing function.

    Args:
        data_dir (str): Path to the directory containing dataset shards.

    Returns:
        wds.WebDataset: The prepared dataset pipeline with preprocessing.
    """
    parsed_speed_perturb_factors = None
    if speed_perturb_factors:
        parsed_speed_perturb_factors = parse_speed_perturb_factors(speed_perturb_factors)

    dataset = (
        wds.WebDataset(glob.glob(os.path.join(data_dir, "shard-*.tar")))
            .decode(wds.torch_audio)
            .to_tuple("audio", "text", "meta")
            .map(lambda sample: {"audio": sample[0], "text": sample[1], "meta": sample[2]})
            .map(
                lambda inputs: preprocess_sample(
                    inputs,
                    do_tokenization,
                    speed_perturb_factors=parsed_speed_perturb_factors,
                )
            )
    )
    return dataset
