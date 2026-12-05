#!/usr/bin/env bash
# Collects the characteristics of the running vLLM deployment on the inference
# host: hardware, driver, software versions, effective launch configuration,
# what vLLM logged at start-up (weights, KV cache, start-up time) and the
# current resource usage. Read-only; run as the vLLM user on the host.
#
# usage: collect.sh <logfile-or-"docker:<container>"> [port]
set -uo pipefail
SRC=${1:-/var/log/vllm/vllm.log}
PORT=${2:-8001}

section() { printf '\n===== %s =====\n' "$1"; }

section "timestamp"
date -Is

section "host"
hostname; uname -r; grep PRETTY_NAME /etc/os-release
lscpu | grep -E "Model name|^CPU\(s\)"
free -g
df -h /opt | tail -1

section "gpu"
nvidia-smi --query-gpu=index,name,compute_cap,memory.total,memory.used,power.limit,pcie.link.gen.current,pcie.link.width.current --format=csv
nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1
nvidia-smi topo -m 2>/dev/null | head -5

section "systemd unit"
systemctl show vllm -p ActiveState -p SubState -p ActiveEnterTimestamp -p ExecStart --no-pager
systemctl is-enabled vllm

section "start script (/opt/vllm/start.sh)"
cat /opt/vllm/start.sh

section "api"
curl -s "localhost:${PORT}/version"; echo
curl -s "localhost:${PORT}/v1/models"; echo

if [[ "$SRC" == docker:* ]]; then
  C=${SRC#docker:}
  section "container"
  docker inspect "$C" --format 'image={{.Config.Image}} digest={{.Image}} created={{.Created}} restart={{.HostConfig.RestartPolicy.Name}}'
  docker image inspect "$(docker inspect "$C" --format '{{.Config.Image}}')" --format 'repo_digests={{.RepoDigests}} size={{.Size}}'
  docker exec "$C" python3 -c "import vllm,torch,transformers;print('vllm',vllm.__version__,'torch',torch.__version__,'cuda',torch.version.cuda,'transformers',transformers.__version__)" 2>/dev/null
  docker exec "$C" sh -c "pip list 2>/dev/null | grep -iE '^(flashinfer|triton|compressed|nvidia-nccl)'"
  LOG=$(mktemp); docker logs "$C" > "$LOG" 2>&1
else
  section "python env"
  /opt/vllm/env/bin/python -c "import vllm,torch,transformers;print('vllm',vllm.__version__,'torch',torch.__version__,'cuda',torch.version.cuda,'transformers',transformers.__version__)"
  /opt/vllm/env/bin/pip list 2>/dev/null | grep -iE '^(flashinfer|triton|compressed|nvidia-nccl)'
  START=$(grep -an "non-default args" "$SRC" | tail -1 | cut -d: -f1)
  LOG=$(mktemp); tail -n +"$START" "$SRC" > "$LOG"
fi

section "startup log (last start)"
grep -aE "non-default args|Model loading took|weights took|Available KV cache|GPU KV cache size|Maximum concurrency|init engine|Graph capturing finished|attention block size|Mamba cache mode|speculative|Engram|engram|PLE|offload|Using .* backend|Starting vLLM|ready to accept|quantization=" "$LOG" | sed -E 's/compilation_config=.*//' | cut -c1-700 | head -60
FIRST=$(grep -aoE "^\S*\s*(INFO|WARNING)?\s*[0-9]{2}-[0-9]{2} [0-9:]{8}" "$LOG" | head -1)
LAST=$(grep -aE "Starting vLLM|ready to accept|Application startup complete" "$LOG" | tail -1 | grep -aoE "[0-9]{2}-[0-9]{2} [0-9:]{8}")
echo "first log timestamp: $FIRST"; echo "ready timestamp: $LAST"

section "processes (RSS)"
ps -eo pid,rss,comm,args --sort=-rss | grep -iE "vllm|VLLM|python" | grep -v grep | head -8 | cut -c1-200

section "weights on disk"
du -sh /opt/vllm/hf_cache/models--* 2>/dev/null
