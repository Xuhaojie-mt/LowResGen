# python main.py --config config/topic_nums/ablation1_layered_k20.yaml --verbose

# python main.py --config config/topic_nums/ablation1_layered_k80.yaml --verbose

# python main.py --config config/topic_nums/ablation1_layered_k160.yaml --verbose

# python main.py --config config/topic_nums/ablation1_layered_k320.yaml --verbose

# python main.py --config config/topic_nums/ablation1_layered_k640.yaml --verbose --workers 16

# python main.py --config config/temperature/ablation1_layered_t01.yaml --verbose

# python main.py --config config/temperature/ablation1_layered_t04.yaml --verbose

# python main.py --config config/temperature/ablation1_layered_t07.yaml --verbose

# python main.py --config config/temperature/ablation1_layered_t12.yaml --verbose

# 3组bashline的生成数据
# python main.py --config config/lao/ablation1_random.yaml --verbose --workers 10

# python main.py --config config/khm/ablation1_random.yaml --verbose --workers 16

# python main.py --config config/azj/ablation1_random.yaml --verbose --workers 16

# # 3组最佳参数配置的生成数据
# python main.py --config config/azj/ablation1_layered.yaml --verbose --workers 16

# python main.py --config config/lao/ablation1_layered.yaml --verbose --workers 16

# python main.py --config config/khm/ablation1_layered.yaml --verbose --workers 16





# python eval/gpt_score.py config/topic_nums/ablation1_layered_k20.yaml
# python eval/gpt_score.py config/topic_nums/ablation1_layered_k80.yaml
# python eval/gpt_score.py config/topic_nums/ablation1_layered_k160.yaml
# python eval/gpt_score.py config/topic_nums/ablation1_layered_k320.yaml
# python eval/gpt_score.py config/topic_nums/ablation1_layered_k640.yaml

python eval/cacu_lao_len.py --input_file /home/xuhaojie/jupyterlab/LLaMA-Factory-06/data/sft_en2lo_layered_2w.json

python eval/cacu_lao_len.py --input_file /home/xuhaojie/jupyterlab/LLaMA-Factory-06/data/sft_en2lo_real_2w.json

python eval/cacu_lao_diversity.py /home/xuhaojie/jupyterlab/LLaMA-Factory-06/data/sft_en2lo_layered_2w.json --field output

python eval/cacu_lao_diversity.py /home/xuhaojie/jupyterlab/LLaMA-Factory-06/data/sft_en2lo_real_2w.json --field output