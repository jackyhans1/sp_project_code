import argparse
from jiwer import wer

# Parse command line arguments
parser = argparse.ArgumentParser(description="Compute WER from a REF/HYP text file")
parser.add_argument("file_path", type=str, help="Path to the REF/HYP results file")
parser.add_argument(
    "--hyp-key",
    default="SF_HYP",
    choices=["HYP", "GREEDY", "SF_HYP"],
    help="Hypothesis line prefix to evaluate",
)
args = parser.parse_args()

refs = []
hyps = []

current_ref = None
hyp_prefix = f"{args.hyp_key}:"

with open(args.file_path, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        if line.startswith("REF:"):
            current_ref = line[len("REF:"):].strip()
        elif line.startswith(hyp_prefix) and current_ref is not None:
            refs.append(current_ref)
            hyps.append(line[len(hyp_prefix):].strip())
            current_ref = None

# Compute WER
test_wer = wer(refs, hyps)
print(f"{args.hyp_key} WER: {test_wer:.4f}")
