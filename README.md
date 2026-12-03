# HA-VLN 2.0 Phase 2 复现流程

## 方法

Codex 读取路线指令和机器人当前的 RGB、Depth，再通过 MCP 调用控制器。`observe` 用来转向、调整相机俯仰和查看画面，`step` 用来前进和停止。模型根据当前画面确认地标、岔路和终点，需要时查询附近地图或已走过的路线。

地图由本地 RGB-D 观测生成。Open3D Hybrid RGB-D 里程计估计相机运动，深度点经反投影后写入滚动的 2.5D 占据地图。地图记录障碍、自由空间、未观测区域、地面高度和轨迹。疑似动态障碍用单独的短期层记录。定位丢失时暂停全局融合，当前深度仍用于近场检查。建图和导航只使用公开的 RGB-D 与指令，仿真器碰撞和路程另行记录供评测。

前进前，控制器用深度检查下一步的身体扫掠范围，发现近场危险时会中断剩余前进动作。在门口、楼梯和家具附近，模型先对准通路中间，再逐步前进。经过行人时，模型可以在当前 RGB 中标出人物框，控制器用深度检查通行间隙。画面变化或前一步明显走短时，先重新观察，再调整方向或绕行。

## 数据拆分和参数

| HA-R2R 拆分 | Episode 数量 | 用途 |
| --- | ---: | --- |
| `val_seen` | 778 | Phase 1 验证 |
| `val_unseen` | 1,839 | Phase 1 验证 |
| `test` | 3,408 | 本页的 Phase 2 推理 |

| 参数 | 取值 |
| --- | --- |
| 模型及推理强度 | `gpt-6.2-sol`，`low` |
| 随机种子 | 78，同时用于 Habitat 和随机抽样 |
| 单步动作 | 前进 0.25 m、转向 15°、俯仰调整 30° |
| 身体几何参考值 | 半径 0.10 m、高度 1.50 m，地图另设 0.02 m 安全余量 |
| 局部地图 | 10 m × 10 m，5 cm 栅格，深度融合范围 0.2–5.0 m |
| 视觉里程计和动态障碍层 | 最多 8 个关键帧，动态占据保留 3 秒 |
| 下文评测命令 | 单卡 50 路并发，每个 Episode 最多 250 步 |

建图参数见 [configs/agent.yaml](configs/agent.yaml)，相机和动作由 [Habitat 适配器](havln_agent/habitat_adapter.py)从官方运行配置读入。模拟器基础配置在镜像内的 `/app/config/challenge_submission.yaml`。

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

全量运行结束后，宿主机上的文件在这几个位置：

| 路径 | 内容 |
| --- | --- |
| `$WORK_ROOT/phase2-full/traces/` | 每个 Episode 的 RGB-D、动作和地图记录 |
| `$WORK_ROOT/phase2-full/test.diagnostic.json` | 推理导出的动作序列 |
| `$WORK_ROOT/phase2-full/batch_status.json` | 场景完成状态 |
| `$WORK_ROOT/phase2-submission/submission.zip` | 最终压缩包，包内是 `test.json` |

如果运行中断，用下面的命令接着跑，跑完再执行打包命令。

```bash
python scripts/run_codex_batch.py --container havln-phase2 --retry-incomplete \
  --output-dir /workspace/phase2-full
```

## 显存和运行时间

本地 GPU 用于 Habitat 渲染和 RGB-D 建图，模型推理在远端运行。用发布镜像在一张 H100 PCIe 80 GB 上启动真实 Phase 2 场景，执行短程观察、转向、前进检查和地图查询。下表是从同一张卡上采样的峰值增量，已扣除测试前的背景占用。

| 同时运行的 Episode 数 | 短轨迹峰值显存增量 |
| ---: | ---: |
| 1 | 约 1.4 GiB |
| 8 | 约 10.4 GiB |
| 16 | 约 20.9 GiB |

历史评测使用单张 H100 和 50 路并发。100 个场景约耗时 **16–19 分钟**，全量 3,408 个场景在每场景最多 200 步时耗时 **7 小时 54 分钟**。历史运行未记录 50 路并发的显存峰值。实际耗时和显存会随模型响应、轨迹长度和场景变化。
