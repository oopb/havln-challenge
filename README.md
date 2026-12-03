# RGB-D social navigation for HA-VLN 2.0

This repository contains the navigation system used for RoboWorld 2026 Track 2. A hosted vision-language model follows route instructions through the Codex CLI. Through MCP, the Habitat controller exposes `observe` for turning, looking and capturing RGB-D, and `step` for forward movement and stopping. It exports executed actions for the Phase 2 `test` split.

The [Phase 2 provenance manifest](phase2-provenance.json) records the submission checksum and maps episode IDs to the corresponding original Git revisions and inference parameters. The commands below run new evaluations of this checkout. Hosted model decisions can vary between evaluations.

## Navigation and human avoidance

- The model follows instruction clauses, confirms landmarks in the current RGB-D view, and can recall a recorded crossing before choosing a branch or stopping.
- Open3D Hybrid RGB-D odometry registers calibrated frames for a rolling **10 m × 10 m** occupancy map with **5 cm** cells, a **0.2–5.0 m** fusion range and up to **eight keyframes**. The map distinguishes unknown space and keeps possible moving obstacles in a separate layer with a **3 s** lifetime. Loss of reliable localization pauses global fusion.
- The next step is checked against the swept footprint with a **0.10 m reference radius**, **1.50 m height** and **0.02 m map margin**. Actions move **0.25 m**, turn **15°** or tilt **30°**. The controller can interrupt queued forward actions. RGB-D motion estimates report short steps, low progress and side deflection.
- Around people, doorways and stairs, the model gets fresh views, aims down the centre of the usable route and takes shorter action sequences. The model can provide a current RGB bounding box for a person. Depth checks clearance in that region and can trigger another observation if the scene changes. Historical occupancy is advisory. The mapper runs locally, with short hints and map details available on demand.

RGB-D preprocessing is in [perception.py](havln_agent/perception.py) and [rgbd_map/](havln_agent/rgbd_map/). Map parameters and sensor setup are in [configs/agent.yaml](configs/agent.yaml), [habitat_adapter.py](havln_agent/habitat_adapter.py) and the image's `/app/config/challenge_submission.yaml`. Simulator collision and path metrics are logged separately for evaluation.

## Training, pretrained models and data

The team used the hosted **OpenAI `gpt-6.2-sol`** model via Codex. Team training, fine-tuning, training commands and training checkpoints are not applicable. The team used no external training datasets. The model provider manages the weights and provides model access through its hosted service. See [the official Codex CLI documentation](https://developers.openai.com/codex/cli/). The official CMA policy is a separate inference entry point.

| HA-R2R split | Episodes | Use |
| --- | ---: | --- |
| `val_seen` | 778 | Phase 1 validation |
| `val_unseen` | 1,839 | Phase 1 validation |
| `test` | 3,408 | Phase 2 inference and submission |

Obtain Matterport3D, HA-R2R, HAPS 2.0, human annotations and navigation meshes through the [official HA-VLN data instructions](https://jostarxiong.github.io/havln2-docs/quick_start/installation/). The repository and simulator image contain code and dependencies. The simulator reads those assets from the external `/data/havln2` mount.

## 🚀 Getting Started

Use Linux amd64, Docker and NVIDIA Container Toolkit. Run the launcher on the host with Python 3.9+ (verified with Python 3.13.12) and a Codex CLI sign-in that can access the specified model. The simulator uses **Python 3.8.20**, **CUDA 11.8**, **PyTorch 2.0.1+cu118**, **Habitat-Lab/Sim 0.1.7** and **Open3D 0.19.0 CUDA**.

Run the commands from the repository root in Bash. Set the real data path and a writable results directory. Get the simulator image from GHCR when registry access is available, or load the provided archive locally.

```bash
export DATA_ROOT=/absolute/path/to/havln2
export WORK_ROOT=/absolute/path/to/havln-results
mkdir -p "$WORK_ROOT"

export HAVLN_IMAGE=ghcr.io/oopb/havln-phase2:submission
docker pull "$HAVLN_IMAGE"
# With the distributed archive, use this in place of docker pull:
# docker load -i /absolute/path/to/havln-phase2-image.tar.zst

docker run -d --name havln-cma --gpus all --shm-size 16g \
  --mount "type=bind,src=$PWD,dst=/toolkit,readonly" \
  --mount "type=bind,src=$DATA_ROOT,dst=/data/havln2,readonly" \
  --mount "type=bind,src=$WORK_ROOT,dst=/workspace" \
  --entrypoint sleep "$HAVLN_IMAGE" infinity

codex login status

phase2_common=(--phase phase2 --split test --container havln-cma \
  --gpu-ids 0 --model gpt-6.2-sol --reasoning-effort low \
  --spatial-mode active --seed 78 --max-steps 250 --timeout-seconds 0 \
  --data-root /data/havln2 --no-auto-archive)
```

### Check prerequisites and run a two-episode smoke test

```bash
python scripts/run_codex_batch.py "${phase2_common[@]}" \
  --episode-start 1 --episode-limit 2 --batch 1 \
  --output-dir /workspace/phase2-preflight --preflight

python scripts/run_codex_batch.py "${phase2_common[@]}" \
  --episode-start 1 --episode-limit 2 --batch 1 \
  --output-dir /workspace/phase2-smoke2
```

Preflight checks prerequisites and episode selection without model calls. The smoke output is diagnostic and is not a submission ZIP. The image command `havln-validate` checks Phase 1 archives. The Phase 2 packager below validates the complete ID set, executed actions and output archive.

### Run 100 randomly selected Phase 2 episodes

```bash
python scripts/run_codex_batch.py "${phase2_common[@]}" \
  --episode-start 1 --random-episodes --episode-limit 100 --batch 50 \
  --output-dir /workspace/phase2-random100-seed78
```

### Run all 3,408 Phase 2 episodes

```bash
python scripts/run_codex_batch.py "${phase2_common[@]}" \
  --episode-start 1 --episode-limit 3408 --batch 50 \
  --output-dir /workspace/phase2-full

python scripts/merge_phase2_submissions.py \
  --run-dirs "$WORK_ROOT/phase2-full" \
  --output-dir "$WORK_ROOT/phase2-submission"
```

Choose a fresh output directory for a new evaluation. To resume an interrupted evaluation, reuse its saved plan:

```bash
python scripts/run_codex_batch.py --container havln-cma --retry-incomplete \
  --output-dir /workspace/phase2-full
```

The run plan is at `$WORK_ROOT/phase2-full/batch_plan.json`. The validated archive contains root-level `test.json`. Upload the archive to [CodaBench](https://www.codabench.org/competitions/18135/).

## 🐳 Build the simulator image

The [Dockerfile](docker/Dockerfile) pins the official HA-VLN base. Place the Open3D 0.19.0 CUDA wheel named in [open3d.sha256](docker/open3d.sha256) inside `docker/`. The checksum pins the exact wheel and the context allowlist limits the build input to the recipe and dependencies.

```bash
docker build --tag ghcr.io/oopb/havln-phase2:submission docker
```

The `/toolkit` bind mount selects the Git checkout. The host runs Codex and handles credentials. The image can also be distributed with `docker save` and loaded with `docker load`.

## Performance and resource use

The evaluation machine used an NVIDIA H100 PCIe with 80 GB VRAM and up to 50 concurrent sessions on one GPU. The GPU runs Habitat rendering and CUDA RGB-D registration. Codex model inference runs remotely. Observed wall times were about 16–19 minutes for 100 episodes and about eight hours for the full test set. The archived evaluations did not log peak VRAM at 50-way concurrency. On smaller GPUs, validate a lower concurrency before increasing `--batch`.

## Replay and other inference entry points

Run Replay Studio on the host and open `http://127.0.0.1:8765`:

```bash
python scripts/serve_agent_replay.py --output-dir "$WORK_ROOT/phase2-random100-seed78"
```

Replay also accepts a diagnostic ZIP via `--archive`. See [Replay Studio](docs/replay_studio.md) for metrics and diagnostics. [Single-episode and MCP usage](docs/codex_mcp_navigation.md), the [API Agent entry point](scripts/run_api_agent.py), [local/cloud routing](docs/hybrid_model_routing.md) and the [CMA exporter](scripts/export_cma_submission.py) remain available.

```bash
PYTHONPATH=.:tests python -m unittest test_codex_navigation test_codex_batch \
  test_forward_body_risk test_merge_phase2_submissions test_replay_studio
docker exec -w /toolkit -e PYTHONPATH=.:tests havln-cma \
  /opt/havln-spatial/bin/python -m unittest test_rgbd_map
```

The [upstream HA-VLN license](assets/media/HA-VLN-MIT-LICENSE.txt) applies to upstream materials. Data and pretrained models retain their original terms.
