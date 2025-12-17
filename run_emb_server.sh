CUDA_VISIBLE_DEVICES=5 \
vllm serve /data/jiku.zhao/model/Qwen3-Embedding-8B \
  --dtype auto \
  --api-key emb-token-abc123 \
  --port 9998 \
  --gpu_memory_utilization 0.4 \
    >./logs/agent_emb_server.log &
echo "vllm服务器的日志: tail -f ./logs/agent_emb_server.log "
