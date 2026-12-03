# HA-VLN 2.0 RGB-D 人感知导航

本仓库用于 RoboWorld 2026 Track 2。系统在 Habitat 中接收自然语言路线指令和第一视角 RGB-D。宿主机上的 Codex CLI 调用托管视觉语言模型，模型通过 MCP 的 `observe` 转向、抬头、低头或刷新画面，通过 `step` 请求前进或停止。程序导出模拟器实际执行的动作。

[Phase 2 复现清单](phase2-provenance.json)记录最终提交包的 SHA-256，以及每个 Episode 对应的原始源码版本和推理参数。下文命令用于从当前公开源码重新运行评测和导出。托管模型的决策与动态人物的时序可能变化，重新推理的动作序列可能与原包不同。

## 方法与避人策略

- 模型依照路线指令行进，用当前 RGB-D 确认地标，必要时查询历史通行位置，并在终点核对指令中的视觉证据。
- Open3D Hybrid RGB-D 视觉里程计根据校准图像估计相对位姿。本地维护 **10 m × 10 m** 滚动占据地图，栅格 **5 cm**，融合深度 **0.2–5.0 m**，最多保留 **8 个关键帧**。动态层保留 **3 秒**的短期证据。定位不可靠时暂停跨帧融合。
- 前进前检查下一步的身体扫掠范围。参考半径 **0.10 m**、高度 **1.50 m**，地图安全余量 **0.02 m**。离散动作每步前进 **0.25 m**、转向 **15°**、调整相机俯仰 **30°**。RGB-D 运动反馈记录短步、低进展和侧偏，控制器可中断队列里的后续前进。
- 遇到行人、门口或楼梯时，用当前视角检查通道，尽量对齐可通行区域中心并逐步通过。模型可标注当前画面中的人物框，控制器用深度检查该区域和扫掠范围。历史占据只作为风险提示。地图计算在本地完成，模型按需查询几何或历史信息。
- 数据读入和相机设置见 [Habitat 适配器](havln_agent/habitat_adapter.py)，深度预处理见 [perception.py](havln_agent/perception.py)，建图见 [rgbd_map](havln_agent/rgbd_map/)。建图参数位于 [configs/agent.yaml](configs/agent.yaml)，模拟器基础配置位于镜像内的 `/app/config/challenge_submission.yaml`。通过独立日志记录碰撞和路程供评测使用。

## 训练、预训练模型和数据

参赛方法调用 **OpenAI `gpt-6.2-sol`**。没有额外训练或微调，因此本方法的训练脚本、训练命令、训练日志、额外训练数据和自训权重均不适用。模型由服务提供方托管，评审方需使用有该模型权限的 Codex 账号。Open3D 用于几何配准。仓库还保留官方 CMA 推理入口，供独立运行基线。 [Codex CLI 官方安装与使用说明](https://developers.openai.com/codex/cli/)

| HA-R2R 数据拆分 | Episode 数量 | 用途 |
| --- | ---: | --- |
| `val_seen` | 778 | Phase 1 验证 |
| `val_unseen` | 1,839 | Phase 1 验证 |
| `test` | 3,408 | Phase 2 推理和提交 |

按官方说明领取 Matterport3D 场景、HAPS 2.0、HA-R2R、人物动作标注和导航网格。将这些数据放在独立目录，运行时只读挂载。Git 和镜像仅分发代码及运行依赖。 [HA-VLN 官方数据安装说明](https://jostarxiong.github.io/havln2-docs/quick_start/installation/)

## 1. 准备源码、镜像和数据

宿主机使用 Linux amd64、Docker、NVIDIA 驱动和 NVIDIA Container Toolkit，并安装 **Python 3.9+** 与 Codex CLI。宿主机验证版本是 Python **3.13.12**、Codex CLI **0.172.0**。镜像内是 Python **3.8.20**、CUDA **11.8**、PyTorch **2.0.1+cu118**、Habitat-Lab/Sim **0.1.7**、Open3D **0.19.0 CUDA**。

以下命令请在同一个 Bash 会话执行。先设置实际数据和结果路径，再校验文件。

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

按不可变摘要拉取镜像。如果 GHCR 返回 `unauthorized`，先执行 `docker login ghcr.io -u YOUR_GITHUB_USERNAME`，使用具有 `read:packages` 权限的 GitHub token，并确认该账户有镜像读取权限。若收到离线镜像归档，执行下方注释中的两行来代替拉取。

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

先用 `--preflight` 检查模型客户端、镜像入口和数据选择。随后实际运行两个 Episode，每个最多 12 步。第二条命令会调用托管模型。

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

冒烟测试用于验证调用和导出流程，12 步上限只服务于快速验证。局部评测写出 `test.diagnostic.json`。Phase 2 正式压缩包要求完整 ID 覆盖。

## 3. 随机测试 100 个 Episode

```bash
python scripts/run_codex_batch.py "${phase2_common[@]}" \
  --episode-start 1 --random-episodes --episode-limit 100 \
  --batch 50 --max-steps 250 --timeout-seconds 0 \
  --output-dir /workspace/phase2-random100-seed78
```

seed 为 78，随机抽样没有重复 ID。正式长运行使用 `--timeout-seconds 0`，由 Episode 步数控制上限。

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

## Docker 重建

[Dockerfile](docker/Dockerfile)固定官方基础镜像摘要，运行环境和建图虚拟环境各有依赖锁。将与 [open3d.sha256](docker/open3d.sha256) 匹配的 Open3D 0.19.0 CUDA wheel 放在 `docker/`，再从仓库根目录执行：

```bash
docker build --tag ghcr.io/oopb/havln-phase2:submission docker
```

直接复现推理推荐使用第 1 节的已发布镜像。基于 Dockerfile 重新构建时，只发送 `docker/.dockerignore` 所允许的配方和依赖文件。

## 耗时与显存

历史评测使用单张 **NVIDIA H100 PCIe 80 GB**、50 路并发。100 个 Episode 约 **16–19 分钟**，全量约 **8 小时**。本地 GPU 负责 Habitat 渲染和 CUDA RGB-D 配准，模型推理由远端服务完成。历史归档缺少 50 路并发的显存峰值，80 GB 是实测机器的设备容量。其他 GPU 可从 `--batch 1` 开始验证，再按设备负载增加并发。

## 回放、其他入口和回归测试

在宿主机启动回放，然后打开 `http://127.0.0.1:8765`：

```bash
python -m pip install numpy pillow
python scripts/serve_agent_replay.py --output-dir "$WORK_ROOT/phase2-random100-seed78"
```

可通过 `--archive` 打开诊断 ZIP。其他入口见 [Replay 说明](docs/replay_studio.md)、[Codex 单场景和 MCP](docs/codex_mcp_navigation.md)、[API Agent](scripts/run_api_agent.py)、[本地与云端路由](docs/hybrid_model_routing.md)和 [CMA 导出](scripts/export_cma_submission.py)。

```bash
PYTHONPATH=.:tests python -m unittest test_codex_navigation test_codex_batch \
  test_forward_body_risk test_merge_phase2_submissions test_replay_studio
docker exec -w /toolkit -e PYTHONPATH=.:tests -e OMP_NUM_THREADS=1 \
  -e OPENBLAS_NUM_THREADS=1 havln-cma \
  /opt/havln-spatial/bin/python -m unittest test_rgbd_map
```

上游代码遵循 [HA-VLN 许可证](assets/media/HA-VLN-MIT-LICENSE.txt)。数据与预训练模型各自遵循原授权。
