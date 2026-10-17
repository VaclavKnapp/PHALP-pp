#!/usr/bin/env bash
# Retrain the released PHALP++ memory reader (bank_attn.pt + appe_pca_clipreid.npz) end to end.  See training/README.md.
#   GPUS=0,1,2,3 bash training/reproduce_reader.sh [step ...]      steps: collect seqs reid pca train install cv (default: all but cv)
# Needs the training-side datasets under $PHALPPP_DATA (eval/README.md) and the model weights (scripts/download_weights.py).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}; GPUS=${GPUS:-0}; WORK=${PHALPPP_WORK:-$PWD/work}; export PHALPPP_WORK=$WORK
A=$WORK/armem; mkdir -p "$A"
STEPS=${*:-collect seqs reid pca train install}
# Released configuration minus the learned reader and the CLIP-ReID memory appearance = the stack the training data comes from.
COLLECT="armem.model=null appearance.name=hmar memory.reid_use_appe=false"

for step in $STEPS; do
  echo "===== $step"
  case $step in
    collect)   # 1. full-length tracking runs of the non-learned stack on train_v2 + val_v2
      for s in train_v2 val_v2; do $PY -m eval.run_benchmark --row ours --variant collect --split $s --gpus "$GPUS" -- $COLLECT; done ;;
    seqs)      # 2. identity-labelled observation streams (HMAR appearance PCA fitted on 80 training clips)
      $PY -m training.build_sequences --variant collect --split train_v2 --out "$A/seqs" --pca "$A/appe_pca_hmar.npz" --pca-fit-clips 80
      $PY -m training.build_sequences --variant collect --split val_v2 --out "$A/seqs" --pca "$A/appe_pca_hmar.npz" ;;
    reid)      # 3. CLIP-ReID embedding of every observation (one shard per GPU)
      IFS=, read -ra G <<< "$GPUS"; n=${#G[@]}; pids=()
      for i in "${!G[@]}"; do CUDA_VISIBLE_DEVICES=${G[$i]} $PY -m training.add_reid_feats --seqs "$A/seqs" --out "$A/reid_raw" \
          --model clipreid_msmt17_sie --shard $i --nshard $n & pids+=($!); done
      wait "${pids[@]}" ;;
    pca)       # 4. CLIP-ReID PCA-96 fitted on train_v2, streams with the re-id appearance
      $PY -m training.make_reid_seqs --seqs "$A/seqs" --raw "$A/reid_raw" --out "$A/seqs_clipreid" --pca "$A/appe_pca_clipreid.npz" --fit-split train_v2 ;;
    train)     # 5. the released recipe: bank_attn, decision-level CE, train_v2 + val_v2, final model only
      CUDA_VISIBLE_DEVICES=${GPUS%%,*} $PY -u -m training.train_armem --models bank_attn --loss ce --folds dataset \
        --fold-datasets hannah,tbbt,chirla,personpath --vcut 1.0 --eval mem --epochs 12 --gt-keep-frac 0.25 --syn-gaps 8 \
        --split train_v2,val_v2 --final-only --seqs "$A/seqs_clipreid" --appe-pca "$A/appe_pca_clipreid.npz" --out "$A/final" ;;
    install)   # 6. use it: configs/phalppp.yaml reads $PHALPPP_CACHE/phalppp/{bank_attn.pt,appe_pca_clipreid.npz}
      echo "trained reader: $A/final/bank_attn.pt (+ appe_pca_clipreid.npz next to it)"
      echo "run with:  python track.py --video <clip> armem.model=$A/final/bank_attn.pt armem.appe_pca=$A/final/appe_pca_clipreid.npz" ;;
    cv)        # 5b. held-out (leave-one-dataset-out) evaluation of the recipe + training / performance curves for the supplement
      python -m training.train_armem --models bank_attn --loss ce --folds dataset --fold-datasets hannah,tbbt,chirla,personpath \
        --vcut 1.0 --eval mem --epochs 12 --gt-keep-frac 0.25 --syn-gaps 8 --split train_v2,val_v2 --curves \
        --seqs "$A/seqs_clipreid" --appe-pca "$A/appe_pca_clipreid.npz" --out "$A/final_cv"
      python -m training.plot_curves --cv "$A/final_cv" ;;
    *) echo "unknown step $step"; exit 2 ;;
  esac
done
