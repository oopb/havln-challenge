# HA-VLN 2.0 Phase 2 复现流程

[复现清单](phase2-provenance.json)记录原始提交包的校验值，以及各 Episode 使用的源码版本和推理参数。以下命令会重新执行推理和导出。托管模型与动态人物的时序可能使新动作序列发生变化。

## 1. 准备源码、镜像和数据

宿主机使用 Linux amd64、Docker、NVIDIA 驱动和 NVIDIA Container Toolkit，并安装 **Python 3.9+** 与 Codex CLI。宿主机验证版本是 Python **3.13.12**、Codex CLI **0.172.0**。镜像内是 Python **3.8.20**、CUDA **11.8**、PyTorch **2.0.1+cu118**、Habitat-Lab/Sim **0.1.7**、Open3D **0.19.0 CUDA**。

根据[官方安装说明](https://jostarxiong.github.io/havln2-docs/quick_start/installation/) 准备 Matterport3D、HA-R2R、HAPS 2.0、人物标注和导航网格。安装 [Codex CLI](https://developers.openai.com/codex/cli/)，准备可访问 `gpt-6.2-sol` 的账号。Docker 镜像封装了模拟器和依赖，运行时挂载自己的官方数据。

以下命令请在同一个 Bash 会话执行，先替换实际数据和结果路径。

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

拉取固定版本的镜像。若 GHCR 返回 `unauthorized`，请先确认 GitHub 账号有该包的读取权限，再执行 `docker login ghcr.io -u YOUR_GITHUB_USERNAME`，并使用具有 `read:packages` 权限的 GitHub token。若收到离线归档，执行代码块注释中的两行来代替拉取。

```bash
export HAVLN_IMAGE=ghcr.io/oopb/havln-phase2@sha256:2ed59d2a0d3e64d9a210f48795d4ed3a94c81147bbfd0a3fe67412ef516a8cfe
docker pull "$HAVLN_IMAGE"
# docker load -i /absolute/path/to/havln-phase2-image.tar.zst
# export HAVLN_IMAGE=ghcr.io/oopb/havln-phase2:submission

docker run -d --name havln-cma --gpus all --shm-size 16g \
  --mount "type=bind,src=$PWD,dst=/toolkit,readonly" \
  --mount "type=bind,src=$DATA_ROOT,dst=/data/havln2,readonly" \
  --mount "type=bind,src=$WORK_ROOT,dst=/workspace" \
  --entrypoint sleep "$HAVLN_IMAGE" infinity

docker exec havln-cma /opt/havln-spatial/bin/python -c \
  'import torch, open3d as o; assert torch.cuda.is_available() and o.core.cuda.device_count() > 0; print(torch.version.cuda, o.__version__)'

codex login
codex login status

phase2_common=(--phase phase2 --split test --container havln-cma \
  --gpu-ids 0 --model gpt-6.2-sol --reasoning-effort low \
  --spatial-mode active --seed 78 --data-root /data/havln2 --no-auto-archive)
```

如果已经创建同名容器，复用前请确认它使用上面的镜像和挂载。也可以换一个容器名，并修改 `phase2_common` 中的值。输出路径以容器内的 `/workspace` 为根，在宿主机对应 `$WORK_ROOT`。

## 2. 两个 Episode 冒烟测试

先用 `--preflight` 检查模型客户端、镜像入口和数据选择。随后用托管模型实际运行两个 Episode，每个最多 12 步。

```bash
python scripts/run_codex_batch.py "${phase2_common[@]}" \
  --episode-start 1 --episode-limit 2 --batch 1 --max-steps 12 \
  --timeout-seconds 180 --output-dir /workspace/phase2-preflight --preflight

python scripts/run_codex_batch.py "${phase2_common[@]}" \
  --episode-start 1 --episode-limit 2 --batch 1 --max-steps 12 \
  --timeout-seconds 180 --output-dir /workspace/phase2-smoke2

python - "$WORK_ROOT/phase2-smoke2/batch_status.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    status = json.load(handle)
assert status["success"] and status["completed_episodes"] == 2
assert status["failed_episodes"] == 0
print("Phase 2 冒烟测试通过，共完成 2 个 Episode")
PY
```

冒烟测试通过后，动作序列保存在 `$WORK_ROOT/phase2-smoke2/test.diagnostic.json`。

## 3. 随机测试 100 个 Episode

```bash
python scripts/run_codex_batch.py "${phase2_common[@]}" \
  --episode-start 1 --random-episodes --episode-limit 100 \
  --batch 50 --max-steps 250 --timeout-seconds 0 \
  --output-dir /workspace/phase2-random100-seed78
```

结果保存在 `$WORK_ROOT/phase2-random100-seed78`。H100 80 GB 上使用了 50 路并发，其他设备可先调低 `--batch`。

## 4. 全量运行并生成 Phase 2 提交包

```bash
python scripts/run_codex_batch.py "${phase2_common[@]}" \
  --episode-start 1 --episode-limit 3408 \
  --batch 50 --max-steps 250 --timeout-seconds 0 \
  --output-dir /workspace/phase2-full

python scripts/merge_phase2_submissions.py \
  --run-dirs "$WORK_ROOT/phase2-full" \
  --output-dir "$WORK_ROOT/phase2-submission"
```

打包工具逐一核对原始 ID、归档动作与实际执行日志。生成的 `$WORK_ROOT/phase2-submission/submission.zip` 根目录只有 `test.json`，应上传至 [CodaBench](https://www.codabench.org/competitions/18135/)。全量运行中断时，在同一输出目录续跑，完成后重新打包：

```bash
python scripts/run_codex_batch.py --container havln-cma --retry-incomplete \
  --output-dir /workspace/phase2-full
```
