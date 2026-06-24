# pylint: disable=import-error, no-member
from __future__ import (absolute_import, division, print_function,
                         unicode_literals)

__author__ = "Chanwoo Kim(chanwcom@gmail.com)"

# Standard imports
import json
import multiprocessing as mp
import os
import time
import torch

if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = torch.float8_e4m3fn

# Third-party imports
from jiwer import wer as jiwer_wer
from pyctcdecode import build_ctcdecoder
import webdataset as wds
from transformers import AutoModelForCTC, AutoProcessor

# Custom imports
import sp_project_code.project_shallow_fusion_language_model_and_data_augmentation_frozen_layer.sample_util as sample_util

db_top_dir = os.environ.get("SP_DATA_DIR", "/scratch/x3397a22/sp_homework/data")
test_dirs = {
    "test-clean": os.path.join(db_top_dir, "test-clean"),
    "test-other": os.path.join(db_top_dir, "test-other"),
}
project_top_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
output_dir = os.path.join(project_top_dir, "output")
lm_dir = os.path.join(project_top_dir, "resources/pretrained_lm/language_model")
alphabet_path = os.path.join(project_top_dir, "resources/pretrained_lm/alphabet.json")
kenlm_model_path = os.path.join(lm_dir, "4-gram.bin")
unigrams_path = os.path.join(lm_dir, "unigrams.txt")
model_dir = os.environ.get(
    "WAV2VEC_CHECKPOINT_DIR",
    os.path.join(output_dir, "checkpoint-2000"),
)
if not os.path.isdir(model_dir):
    raise FileNotFoundError(f"Wav2Vec2 checkpoint not found: {model_dir}")

processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
model = AutoModelForCTC.from_pretrained(model_dir, local_files_only=True)


def get_decoder_labels():
    if os.path.isfile(alphabet_path):
        with open(alphabet_path, "r", encoding="utf-8") as f:
            return json.load(f)["labels"]

    vocab = processor.tokenizer.get_vocab()
    labels = [token for token, _ in sorted(vocab.items(), key=lambda item: item[1])]
    special_token_map = {
        processor.tokenizer.pad_token: "",
        processor.tokenizer.word_delimiter_token: " ",
        processor.tokenizer.unk_token: "⁇",
    }
    return [special_token_map.get(token, token) for token in labels]


def load_unigrams():
    if not os.path.isfile(unigrams_path):
        return None
    with open(unigrams_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def build_language_model_decoder():
    if not os.path.isfile(kenlm_model_path):
        raise FileNotFoundError(
            f"KenLM model not found: {kenlm_model_path}. "
            "Download language_model/4-gram.bin before running inference."
        )

    alpha = float(os.environ.get("SF_ALPHA", "0.5"))
    beta = float(os.environ.get("SF_BETA", "1.5"))
    unk_score_offset = float(os.environ.get("SF_UNK_SCORE_OFFSET", "-10.0"))
    decoder = build_ctcdecoder(
        labels=get_decoder_labels(),
        kenlm_model_path=kenlm_model_path,
        unigrams=load_unigrams(),
        alpha=alpha,
        beta=beta,
        unk_score_offset=unk_score_offset,
        lm_score_boundary=True,
    )
    print(
        "Loaded pretrained LibriSpeech 4-gram KenLM "
        f"from {kenlm_model_path} with alpha={alpha}, beta={beta}",
        flush=True,
    )
    return decoder


def decode_greedy(logits):
    pred_ids = torch.argmax(logits, dim=-1)
    return processor.batch_decode(pred_ids)


def transcribe_batch(batch_inputs, device, decoder, beam_width, decode_pool):
    """Run batched CTC inference and decode with greedy plus shallow fusion."""
    inputs = [{"input_values": input_values} for input_values in batch_inputs]
    batch = processor.pad(
        inputs,
        padding="longest",
        return_tensors="pt",
        return_attention_mask=True,
    )
    batch = {key: value.to(device) for key, value in batch.items()}

    with torch.inference_mode():
        logits = model(**batch).logits

    greedy_predictions = decode_greedy(logits)
    logits_np = logits.float().cpu().numpy()
    fusion_predictions = decoder.decode_batch(
        decode_pool,
        logits_np,
        beam_width=beam_width,
        beam_prune_logp=float(os.environ.get("SF_BEAM_PRUNE_LOGP", "-10.0")),
        token_min_logp=float(os.environ.get("SF_TOKEN_MIN_LOGP", "-5.0")),
    )
    return greedy_predictions, fusion_predictions


def write_results(dataset_name, dataset, output_file, decoder, beam_width, batch_size=16):
    """Write REF/HYP pairs to a file using real batched model inference."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    decoder_workers = int(os.environ.get("SF_DECODER_WORKERS", "8"))
    model.to(device)
    model.eval()

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        all_refs = []
        greedy_hyps = []
        fusion_hyps = []
        batch_refs = []
        batch_inputs = []
        processed = 0
        next_log = 100
        start_time = time.time()

        def flush_batch():
            nonlocal next_log, processed
            if not batch_inputs:
                return
            greedy_predictions, fusion_predictions = transcribe_batch(
                batch_inputs, device, decoder, beam_width, decode_pool
            )
            for ref, greedy_prediction, fusion_prediction in zip(
                batch_refs, greedy_predictions, fusion_predictions
            ):
                f.write(f"REF: {ref}\n")
                f.write(f"GREEDY: {greedy_prediction}\n")
                f.write(f"SF_HYP: {fusion_prediction}\n\n")
            all_refs.extend(batch_refs)
            greedy_hyps.extend(greedy_predictions)
            fusion_hyps.extend(fusion_predictions)
            processed += len(batch_inputs)
            f.flush()
            elapsed = max(time.time() - start_time, 1e-6)
            rate = processed / elapsed
            print(
                f"[{dataset_name}] Inference processed {processed} samples "
                f"({rate:.3f} samples/sec)",
                flush=True,
            )
            while processed >= next_log:
                print(f"[{dataset_name}] Inference processed {next_log} samples", flush=True)
                next_log += 100
            batch_refs.clear()
            batch_inputs.clear()

        with mp.get_context("fork").Pool(processes=decoder_workers) as decode_pool:
            for data in dataset:
                batch_refs.append(data["labels"])
                batch_inputs.append(data["input_values"])
                if len(batch_inputs) == batch_size:
                    flush_batch()

            flush_batch()
        print(f"[{dataset_name}] Inference completed {processed} samples", flush=True)
        if all_refs:
            greedy_wer = jiwer_wer(all_refs, greedy_hyps)
            fusion_wer = jiwer_wer(all_refs, fusion_hyps)
            print(f"[{dataset_name}] Greedy WER: {greedy_wer:.6f}", flush=True)
            print(f"[{dataset_name}] Shallow Fusion WER: {fusion_wer:.6f}", flush=True)


def main():
    decoder = build_language_model_decoder()
    beam_width = int(os.environ.get("SF_BEAM_WIDTH", "100"))
    batch_size = int(os.environ.get("INFERENCE_BATCH_SIZE", "16"))
    dataloader_workers = int(os.environ.get("INFERENCE_DATALOADER_WORKERS", "1"))
    print(f"Shallow fusion beam_width={beam_width}", flush=True)
    print(
        f"Shallow fusion decoder_workers={os.environ.get('SF_DECODER_WORKERS', '8')}",
        flush=True,
    )
    print(f"Inference batch_size={batch_size}", flush=True)
    print(f"Inference dataloader_workers={dataloader_workers}", flush=True)
    for dataset_name, test_top_dir in test_dirs.items():
        print(f"=== Start Inference: {dataset_name} ===", flush=True)
        test_dataset = wds.WebLoader(
            sample_util.make_dataset(test_top_dir, False),
            batch_size=None,
            num_workers=dataloader_workers,
            shuffle=False,
        )
        output_file = os.path.join(output_dir, f"{dataset_name}_result_shallow_fusion.txt")
        write_results(
            dataset_name,
            test_dataset,
            output_file,
            decoder,
            beam_width,
            batch_size=batch_size,
        )


if __name__ == "__main__":
    main()
