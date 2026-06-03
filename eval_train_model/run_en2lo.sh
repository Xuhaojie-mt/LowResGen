# python infer_en2lo_vllm.py \
#   --model-name my_qwen3_lora \
#   --output-prefix output/qwen8b_en2lo_r2/output_lo

python bench_en2lo_throughput.py \
  --model-name Qwen3-8B \
  --num-workers 1 \
  --warmup-requests 10 \
  --detail-jsonl output/en2khm_bench_detail_2.jsonl