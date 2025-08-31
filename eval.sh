#!/bin/bash
# export CUDA_VISIBLE_DEVICES=0

python test.py \
    --model-path Qwen/Qwen2-VL-7B-Instruct \
    --gpu_num 1 \
    --modal vision \
    --downsample_ratio 1 \
    --type single
