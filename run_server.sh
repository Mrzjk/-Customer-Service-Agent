
CUDA_VISIBLE_DEVICES=2 \
vllm serve /opt/nlp/MODELS/Qwen/Qwen3-32B \
  --dtype auto \
  --api-key token-abc123 \
  --port 9999 \
  --gpu_memory_utilization 0.65 \
  --reasoning-parser qwen3 \
  --quantization bitsandbytes \
  --max_model_len 30000 \
  --max_num_seqs 6 \
    >./logs/agent_server.log &
echo "vllm服务器的日志: tail -f ./logs/agent_server.log "
