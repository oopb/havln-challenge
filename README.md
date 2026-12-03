# HA-VLN 2.0 Phase 2 复现流程

## 1. 准备源码、镜像和数据

需要 Linux amd64、NVIDIA GPU、Docker 和 NVIDIA Container Toolkit。宿主机安装 Python 3.9 或更新版本，以及 [Codex CLI](https://developers.openai.com/codex/cli/)。运行时使用有 `gpt-6.2-sol` 权限的账号。镜像内使用 Python 3.8.20、CUDA 11.8、PyTorch 2.0.1+cu118、Habitat-Lab/Sim 0.1.7 和 Open3D 0.19.0 CUDA。

按[官方安装说明](https://jostarxiong.github.io/havln2-docs/quick_start/installation/)下载数据。下面用 `DATA_ROOT` 指向数据目录，用 `WORK_ROOT` 保存结果。

替换下面两个路径。所有命令在同一个 Bash 会话里执行。

```bash
git clone https://github.com/oopb/havln-challenge.git
cd havln-challenge

export DATA_ROOT=/absolute/path/to/havln2
export WORK_ROOT=/absolute/path/to/havln-results
mkdir -p "$WORK_ROOT"

test -d "$DATA_ROOT/scene_datasets" &&
test -d "$DATA_ROOT/HAPS2_0" &&
test -d "$DATA_ROOT/recompute_navmesh" &&
test -r "$DATA_ROOT/Multi-Human-Annotations/human_motion.json" &&
printf '%s  %s\n' \
  cd476d48f06ead2234fd17af9cc8e19a3852284f50932e700bcc5601130eb47d \
  "$DATA_ROOT/HA-R2R/test/test.json.gz" | sha256sum -c
```

拉取镜像并启动容器。

```bash
export HAVLN_IMAGE=ghcr.io/oopb/havln-phase2@sha256:2ed59d2a0d3e64d9a210f48795d4ed3a94c81147bbfd0a3fe67412ef516a8cfe
docker pull "$HAVLN_IMAGE"

docker run -d --name havln-phase2 --gpus all --shm-size 16g \
  --mount "type=bind,src=$PWD,dst=/toolkit,readonly" \
  --mount "type=bind,src=$DATA_ROOT,dst=/data/havln2,readonly" \
  --mount "type=bind,src=$WORK_ROOT,dst=/workspace" \
  --entrypoint sleep "$HAVLN_IMAGE" infinity

docker exec havln-phase2 /opt/havln-spatial/bin/python -c \
  'import torch, open3d as o; assert torch.cuda.is_available() and o.core.cuda.device_count() > 0; print(torch.version.cuda, o.__version__)'

codex login
codex login status

phase2_common=(--phase phase2 --split test --container havln-phase2 \
  --gpu-ids 0 --model gpt-6.2-sol --reasoning-effort low \
  --spatial-mode active --seed 78 --data-root /data/havln2 --no-auto-archive)
```

容器内的 `/workspace` 对应宿主机的 `$WORK_ROOT`。如果已有名为 `havln-phase2` 的容器，可换个名字，并同步修改后续命令里的容器名。

## 2. 先跑两个场景

第一条命令检查环境和数据，第二条实际运行两个场景，每个最多 12 步。

```bash
python scripts/run_codex_batch.py "${phase2_common[@]}" \
  --episode-start 1 --episode-limit 2 --batch 1 --max-steps 12 \
  --timeout-seconds 180 --output-dir /workspace/phase2-preflight --preflight

python scripts/run_codex_batch.py "${phase2_common[@]}" \
  --episode-start 1 --episode-limit 2 --batch 1 --max-steps 12 \
  --timeout-seconds 180 --output-dir /workspace/phase2-check2

python - "$WORK_ROOT/phase2-check2/batch_status.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    status = json.load(handle)
assert status["success"] and status["completed_episodes"] == 2
assert status["failed_episodes"] == 0
print("两个场景已完成")
PY
```

动作序列保存在 `$WORK_ROOT/phase2-check2/test.diagnostic.json`。

## 3. 随机跑 100 个场景

```bash
python scripts/run_codex_batch.py "${phase2_common[@]}" \
  --episode-start 1 --random-episodes --episode-limit 100 \
  --batch 50 --max-steps 250 --timeout-seconds 0 \
  --output-dir /workspace/phase2-random100-seed78
```

结果保存在 `$WORK_ROOT/phase2-random100-seed78`。H100 80 GB 上使用了 50 路并发，其他设备可先调低 `--batch`。

## 4. 跑完 3,408 个场景并打包

```bash
python scripts/run_codex_batch.py "${phase2_common[@]}" \
  --episode-start 1 --episode-limit 3408 \
  --batch 50 --max-steps 250 --timeout-seconds 0 \
  --output-dir /workspace/phase2-full

python scripts/merge_phase2_submissions.py \
  --run-dirs "$WORK_ROOT/phase2-full" \
  --output-dir "$WORK_ROOT/phase2-submission"
```

结果在 `$WORK_ROOT/phase2-submission/submission.zip`，包内是 `test.json`。

如果运行中断，用下面的命令接着跑，跑完再执行打包命令。

```bash
python scripts/run_codex_batch.py --container havln-phase2 --retry-incomplete \
  --output-dir /workspace/phase2-full
```
