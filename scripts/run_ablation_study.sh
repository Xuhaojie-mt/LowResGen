# CUDA_VISIBLE_DEVICES=0 python score_en2lo_nll.py \
#   --model_name_or_path /home/xuhaojie/jupyterlab/models/Qwen3-8B \
#   --input_jsonl /home/xuhaojie/jupyterlab/TopxGenPro/output/para_data/real_2w.jsonl \
#   --output_jsonl /home/xuhaojie/jupyterlab/TopxGenPro/output/para_data/real_2w_scored.jsonl \
#   --batch_size 32 \
#   --max_length 2048 \
#   --append_eos


python sort.py \
  --input_jsonls /home/xuhaojie/jupyterlab/TopxGenPro/output/para_data/lao_output_layered_scored_10w.jsonl /home/xuhaojie/jupyterlab/TopxGenPro/output/para_data/real_2w_scored.jsonl \
  --output_jsonl lao_scored_merged_sorted.jsonl \
  --sort_key nll_score \
  --chunk_size 50000 \
  --null_last