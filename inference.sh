CUDA_VISIBLE_DEVICES=0 python inference.py \
    --eval_json_path "./assets/test.json" \
    --dit_lora_path "./model/PositionIC/dit_lora.safetensors" \
    --saved_dir "./samples" \
    --width 1024 \
    --height 1024 \
    --ref_size 512 \
    --seed 3407 \
    --rope_type "uno" \
    --a 5 