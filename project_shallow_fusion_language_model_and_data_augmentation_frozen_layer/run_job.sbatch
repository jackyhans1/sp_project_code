#!/bin/sh
#SBATCH -J wav2vec_project
#SBATCH -p amd_h200nv_8
#SBATCH -w gpu54                         # 특정 노드(gpu54)를 명시하여 지정
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -o %x_%j.out
#SBATCH -e %x_%j.err
#SBATCH --time=4:30:00                # 최대 2일 제한 준수
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1                     # 단일 GPU 사용
#SBATCH --comment=python                 

set -e

# 1. 환경 준비 (기존 모듈 초기화 후 이전 확인한 CUDA 12.9 환경 바인딩)
module purge
module load cuda/12.8                    # 자동으로 12.4.1/12.9로 리다이렉트되어 nvcc 매칭됨

# 2. 아나콘다 환경 활성화
source /scratch/x3397a22/anaconda3/etc/profile.d/conda.sh
conda activate py3_10_hf

# 3. 작업 디렉토리 이동
cd "$(dirname "$0")"

# 4. Pretrained KenLM shallow fusion decoding 설정
# These defaults match the pretrained HF LibriSpeech 4-gram decoder attrs.
export SF_ALPHA=0.5
export SF_BETA=1.5
export SF_BEAM_WIDTH=100
export SF_BEAM_PRUNE_LOGP=-20.0
export SF_TOKEN_MIN_LOGP=-20.0
export SF_DECODER_WORKERS=7
export INFERENCE_DATALOADER_WORKERS=1
export INFERENCE_BATCH_SIZE=16
export WAV2VEC_CHECKPOINT_DIR="$(pwd)/output/checkpoint-2000"
export SPEC_AUGMENT_MASK_TIME_PROB=0.05
export SPEC_AUGMENT_MASK_TIME_LENGTH=10
export SPEC_AUGMENT_MASK_FEATURE_PROB=0.05
export SPEC_AUGMENT_MASK_FEATURE_LENGTH=10
export SPEED_PERTURB_FACTORS=0.9,1.0,1.1

# 5. 코드 실행 (srun 사용 필수)
export FREEZE_FEATURE_ENCODER=1
export FREEZE_ENCODER_LAYERS=6

echo "=== Start Finetuning with SpecAugment, Speed Perturbation, and Frozen Layers ==="
srun python wav2vec_finetuning.py

echo "=== Start Inference ==="
srun python wav2vec_inference.py
