# Learning to Manipulate a New Object from Action-Free Videos

McGill ECSE 552 (Deep Learning), Fall 2026, group 9. A UR5e arm with a Robotiq gripper
(OCBench, MuJoCo) moves a cube or block into a goal square, seen by three RGB cameras. Labeled demos
exist only for the red **source** cube; each **target** object has only videos. An inverse
dynamics model (IDM), adapted with DANN, labels those videos, and an image-only ACT policy
trains on both. Plan, methods (a)–(f), requirements R1–R6: [proposal](docs/proposal/main.pdf).

## Where we are (24 November 2026)

Done with 3 seeds: baseline (a), augmentation (e), oracle (d) and the unadapted IDM (b)
([results](#status-21-november-2026)). DANN (c): seed 0 of the adapted IDM and its policies.

1. **Appearance shifts do not need target videos.** Colour jitter on the source data, with
   no target data, reaches 98.7% on the blue cube A, above the oracle (85.7%).
2. **Behaviour shifts do.** On E the grasp must turn by 90°: baseline 0%, augmentation
   0.3%, oracle 89.0%. A baseline that also sees 100 turned source demos reaches 2.3%, so
   the turn has to be learned from E's videos.
3. **Judge (b) and (c) on E and D.** D leaves 26 points between augmentation (66.7%) and
   the oracle (92.7%). Use A only to check the pipeline.
4. **B and C give no usable gap**: B's baseline is already 82%, and C's oracle is below
   its baseline.
5. **Variance is high** (tens of points across seeds and checkpoints): always 3 seeds,
   select checkpoints with rollouts, compare per seed.
6. **Action-free videos work.** With IDM pseudo-labels and no target action, (b) recovers
   0.97, 0.90 and 1.07 of the oracle's gain on A, D and E (R4 met): 17 points above
   augmentation on D, level with the oracle on E; on A augmentation is better.
7. **The IDM labels only motions it has seen.** E needs the 100 turned source demos (wrist
   error 0.79 → 0.27 rad); the remaining errors are full wrist turns, which a filter on the
   labels drops without changing the success.
8. **R5 fails on E** (source 71.0%, −19.7 points) because of one seed of three; it holds on
   A and D, and on E without the filter (ablation).
9. **DANN makes the labels worse, and the policies fail.** Seed 0 of the adapted IDM labels
   A, D and E 3 to 4 times worse than (b), by a constant wrist offset (0.5 to 1 rad); the
   control without the reversed gradient is worse still, so training with target images in
   the batches is the main cause. Its policies (seed 0) reach 6%, 0% and 0% on A, D and E,
   the level of (a), and fail at the grasp ([dann.md](docs/experiments/dann.md)).
10. **LAPA (h) is implemented but not run.** The first (h) design (a home-grown VQ latent
    action model + ACT-like latent policy, 24 November) was not a faithful implementation
    of the original LAPA; it is replaced (28 November) by the official LAQ code (vendored,
    scaled down, 8^4 latent actions, NSVQ) plus an action decoder g as our extension, which
    labels the target videos for the same ACT training as (b)
    ([lapa.md](docs/experiments/lapa.md), [plan](notes/plan-lapa.md)). Nothing has run on
    Modal and no result exists: none of the findings above covers it.

Next: the instructor's feedback ([Next steps](#next-steps)).
Details: [baselines.md](docs/experiments/baselines.md),
[augmentation.md](docs/experiments/augmentation.md), [target_E.md](docs/experiments/target_E.md),
[report](docs/report/main.pdf). Data and visualizer links: [Collections](#collections). Rules for coding agents:
[AGENTS.md](AGENTS.md).

![Expert episode: front, side and wrist cameras](docs/episode.gif)

![Initial state of every object (seed 0): front, side and wrist cameras](docs/scene.png)

## Objects

Only the manipulated object changes; robot, cameras, goal, initial states (same seed, same
start for every object) and expert settings are shared. Defined in
[`src/action_free/objects.py`](src/action_free/objects.py); look at one with
`MUJOCO_GL=egl uv run python scripts/render_cameras.py --object C`.

| Object | Shape (cm), colour | Changes vs source | Expert grasp | Episodes (`deterministic`) | Seeds from | Expert success |
|---|---|---|---|---|---|---:|
| source | 6 x 6 x 6 cube, red | (labeled demos) | across 6 cm, at the centre | [300](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-block/tree/main/source-deterministic-n300-seed0) + [50 held-out](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-block/tree/main/source-deterministic-test-n50-seed50000) | 0 / 50,000 | 99.7% |
| A | 6 x 6 x 6 cube, blue | appearance | as source | [200](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-block/tree/main/A-deterministic-n200-seed100000) | 100,000 | 100% |
| B | 9 x 6 x 6 block, red | geometry | as source (across the 6 cm side) | [200](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-block/tree/main/B-deterministic-n200-seed200000) | 200,000 | 99.0% |
| C | 9 x 7 x 6 block, red | geometry and grasp width | across the 7 cm side, 2 cm above the centre | [200](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-block/tree/main/C-deterministic-n200-seed300000) | 300,000 | 100% |
| D | 9 x 7 x 6 block, blue | appearance, geometry and grasp width | as C | [200](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-block/tree/main/D-deterministic-n200-seed400000) | 400,000 | 100% |
| E | 6 x 9 x 6 block, red | behaviour: 9 cm does not fit the gripper | across the 6 cm side, gripper turned by 90° | [200](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-block/tree/main/E-deterministic-n200-seed500000) | 500,000 | 93.9% |
| source, turned grasp | 6 x 6 x 6 cube, red | (labeled demos, IDM only) | every grasp turned by 90° | [100](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-block/tree/main/source-turned-n100-seed600000) | 600,000 | 100% |

Targets are action-free videos for every method; their stored actions are only for the
oracle (d) and evaluation. Blocks come from the fork's `object_size` argument: the 9 cm side
lies along x (along y for E), and success needs the whole block inside the 12 cm square. The
expert never turns the grasp by 90 degrees, except for E, whose 9 cm side lies across the
8.5 cm gripper ([target_E.md](docs/experiments/target_E.md)). C and D are grasped higher because the gripper linkage hits a
7 cm block at its centre height (47% of episodes needed a second grasp attempt; 12% when
grasping 2 cm higher, the same as the source).

```bash
hf download Autobrik/ecse552-ocbench-block --repo-type dataset --local-dir data \
    --revision <[hub] revision in configs/data.toml> --include "C-deterministic-*/*"
```

## Status (21 November 2026)

| Method | State | Where |
|---|---|---|
| Data: source and targets A, B, C, D, E | Done | [Objects](#objects) |
| (a) Baseline: ACT on source only | Done, 3 seeds | [baselines.md](docs/experiments/baselines.md) |
| (d) Oracle: source + target with true actions | Done, 3 seeds for A, B, C, D, E | [baselines.md](docs/experiments/baselines.md) |
| (e) Augmentation: source only, colour jitter | Done, 3 seeds; settings open to review | [augmentation.md](docs/experiments/augmentation.md) |
| (b) IDM | Done, 3 seeds on A, D, E (and E without the label filter) | [idm.md](docs/experiments/idm.md), `configs/act_idm_{A,D,E}.toml` |
| (c) DANN | Seed 0: labels worse than (b), policies 6%, 0%, 0% on A, D, E; seeds 1 and 2 not run | [dann.md](docs/experiments/dann.md), `configs/idm_dann_{A,D,E}.toml`, `configs/act_dann_{A,D,E}.toml` |
| (g) Iterative BCO on D | Protocol and code, no run | [bco.md](docs/experiments/bco.md), `configs/{idm,act}_bco_D_r{1,2}.toml` |
| (h) LAPA labeler | Seed 0 run (A 89%, D 62%, E 93%); LAQ 2.45 h + g 0.15 h + ACT ~3 h each; selection, test and diagnostics in [lapa.md](docs/experiments/lapa.md) | [lapa.md](docs/experiments/lapa.md), `configs/laq.toml`, `configs/lapa_g.toml`, `configs/act_lapa_{A,D,E}.toml` |

Test success, 100 rollouts per object, mean ± std of 3 seeds. Original ACT
(`third_party/act`, unmodified), images only, 300 source demos.

| Tested on | (a) Baseline | (e) Augmentation | (b) IDM for that target | (d) Oracle for that target |
|---|---:|---:|---:|---:|
| source (red cube) | 90.7 ± 12.1% | 95.0 ± 5.0% | 71.0–93.3% (per target) | 87.0–96.3% (per target) |
| A (blue cube) | 0.3 ± 0.6% | **98.7 ± 1.5%** | 83.0 ± 17.8% | 85.7 ± 14.0% |
| B (red 9x6x6 block) | 82.3 ± 16.0% | 90.7 ± 10.1% | - | 88.3 ± 5.9% |
| C (red 9x7x6 block) | 59.0 ± 20.0% | 68.0 ± 16.5% | - | 46.0 ± 37.5% |
| D (blue 9x7x6 block) | 0% | 66.7 ± 7.6% | 83.7 ± 11.0% | **92.7 ± 4.2%** |
| E (red 6x9x6 block, turned grasp) | 0% | 0.3 ± 0.6% | **95.0 ± 2.6%** | 89.0 ± 7.2% |

- **Oracle C**: seed 0 was a bad run (3%, confirmed on a second set of rollouts); seeds 1
  and 2 reach 72% and 63% ([baselines.md](docs/experiments/baselines.md)).
- **Control on E**: baseline on the source plus the 100 turned source demos, 2.3 ± 3.2% on
  E and 84.3 ± 4.5% on source ([target_E.md](docs/experiments/target_E.md)).
- **(b) on the source**: 92.7% (A), 93.3% (D), 71.0% (E; seed 0 reaches 43%). E without the
  label filter: 95.3% on E, 86.0% on source ([idm.md](docs/experiments/idm.md)).
- Project data: the `deterministic` collections (cube yaw fixed at 0; expert without detours,
  at fixed speed and without 90° grasp turns). The `stochastic` ones (stock OCBench) and the
  results on earlier data ([act_original.md](docs/experiments/act_original.md)) are references.

### Task success, model size, and training time of ACT policies trained on source and pseudo-labeled target demonstrations, by labeling method

| Statistic | IDM (b) | LAPA (h) | Iterative BCO (g) |
|---:|---:|---:|---:|
| A | 83.0 ± 17.8% (63 / 89 / 97) | 89% |  |
| D | 83.7 ± 11.0% (75 / 80 / 96) | 62% |  |
| E | 95.0 ± 2.6% (98 / 94 / 93) | 93% |  |
| source (each target's config) | 92.7 / 93.3 / 71.0% | 92 / 95 / 80% |  |
| Parameters | IDM 12.0M | LAQ 44.8M + g 12.0M |  |
| Training time (A10G) | IDM 0.16 h/seed | LAQ 2.45 h + g 0.15 h |  |

- LAPA (h) is one seed (seed 0); its 95% Wilson intervals over the 100 test rollouts: A 89%
  [81, 94], D 62% [52, 71], E 93% [86, 97]; source 92% [85, 96] (A config), 95% [89, 98]
  (D config), 80% [71, 87] (E config).
- IDM (b): mean ± std over 3 seeds, per-seed values in parentheses.
- The shared ACT policy (66.5M) and its training are identical for every method and omitted;
  training time is the labeler's A10G loops. Sources: [idm.md](docs/experiments/idm.md),
  [lapa.md](docs/experiments/lapa.md), [bco.md](docs/experiments/bco.md).

## Setup

Linux, [uv](https://docs.astral.sh/uv/), NVIDIA GPU with EGL for rendering.

```bash
git clone --recurse-submodules https://github.com/BrikHMP18/ecse-552-project.git
cd ecse-552-project
uv sync --locked
uv run pytest
MUJOCO_GL=egl uv run python scripts/render_cameras.py   # (3, 224, 224, 3)
```

Update: `git pull && git submodule update --init --recursive && uv sync --locked`.
If torch then cannot load `libcudnn`, recreate the env: `rm -rf .venv && uv sync --locked`.

## Workflow

```bash
# Collect (seeds: configs/data.toml), check, publish
MUJOCO_GL=egl uv run python scripts/collect_demos.py --object source --num-episodes 300 --base-seed 0
MUJOCO_GL=egl uv run python scripts/replay_episode.py data/source-deterministic-n300-seed0/episode_00000.npz
uv run python scripts/view_episode.py data/source-deterministic-n300-seed0 --episodes 0 1 2
uv run python scripts/upload_dataset_hf.py data/source-deterministic-n300-seed0 data/A-deterministic-n200-seed100000
uv run --with 'lerobot[dataset]' python scripts/upload_lerobot_hf.py data/*-deterministic-*   # one LeRobot dataset per collection
uv run --with 'lerobot[dataset]' python scripts/upload_lerobot_hf.py data/E-deterministic-n200-seed500000 \
    --labels idm_turned-seed0 --user <hf-user>   # with the pseudo-labels, for the visualizer

# Train original ACT on Modal (pushes checkpoints to HF)
modal run scripts/modal_train.py --smoke
modal run --detach scripts/modal_train.py --num-episodes 300 --seeds 0,1,2
modal run --detach scripts/modal_train.py --config configs/act_oracle_A.toml --seeds 0   # oracle (d)

# Select (validation rollouts), test once, diagnose
hf download Autobrik/ecse552-act-deterministic --local-dir outputs/act_deterministic
MUJOCO_GL=egl uv run python scripts/select_checkpoint.py outputs/act_deterministic/n300/seed*
MUJOCO_GL=egl uv run python scripts/evaluate_policy.py outputs/act_deterministic/n300/seed0/selected.ckpt --object A
MUJOCO_GL=egl uv run python scripts/diagnose_failures.py outputs/act_deterministic/n300/seed0/selected.ckpt
MUJOCO_GL=egl uv run --with gradio python scripts/play_policy.py   # watch rollouts live: http://localhost:7860
```

Modal access: ask Brik. Runs that publish require a clean working tree.

## Protocol

Fixed in [`configs/data.toml`](configs/data.toml) `[protocol]` before results:

- **Data:** the `deterministic` collections (scene `fixed_yaw`, expert `deterministic`) for
  every method and object; the `stochastic` ones (stock OCBench) are a reference.
- **R2:** 100 source demos if they reach 80% on validation rollouts, else 300 (proposal).
  Decided 10 November: **300** (100 demos reach 37%).
- **ACT:** upstream code and hyperparameters; chunk 20 (2 s at 10 Hz), 2,000 epochs, upstream's
  random 80/20 episode split, absolute joint targets as actions, temporal ensembling (k = 0.01)
  at evaluation. Only change: robot state is zeroed (R3, images only).
- **Several collections:** a run's episodes are the source demos followed by the target
  episodes (`[[targets]]` in the config: stored actions for (d), pseudo-labels for (b)/(c));
  ACT's 80/20 split is drawn over all of them, so (a) and (d) split differently.
- **Selection:** `policy_best.ckpt` (upstream: lowest validation loss) vs `policy_last.ckpt`,
  100 source validation rollouts (seeds 900,000+); ties to best.
- **Test:** each selected checkpoint once, 100 rollouts per object (seeds 1,000,000+), 3 seeds;
  mean, std, 95% CI. GPU rendering is not bit-exact, so reruns vary; report intervals.
- Held-out source demos (seeds 50,000+) are only for the IDM test error.
- Source demos with a turned grasp (seeds 600,000+) train only the IDM, never a policy
  ([target_E.md](docs/experiments/target_E.md)).

## Data and models

| | |
|---|---|
| Episodes (`.npz`) | [Autobrik/ecse552-ocbench-block](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-block) |
| LeRobot copies and visualizer | [Collections](#collections) below |
| ACT checkpoints | (a) [ecse552-act-deterministic](https://huggingface.co/Autobrik/ecse552-act-deterministic); (d) [-act-oracle-A](https://huggingface.co/Autobrik/ecse552-act-oracle-A), [-B](https://huggingface.co/Autobrik/ecse552-act-oracle-B), [-C](https://huggingface.co/Autobrik/ecse552-act-oracle-C), [-D](https://huggingface.co/Autobrik/ecse552-act-oracle-D); (e) [-act-augment](https://huggingface.co/Autobrik/ecse552-act-augment); (b) [-act-idm-A](https://huggingface.co/Autobrik/ecse552-act-idm-A), [-D](https://huggingface.co/Autobrik/ecse552-act-idm-D), [-E](https://huggingface.co/Autobrik/ecse552-act-idm-E); (c) [-act-dann-A](https://huggingface.co/Autobrik/ecse552-act-dann-A), [-D](https://huggingface.co/Autobrik/ecse552-act-dann-D), [-E](https://huggingface.co/Autobrik/ecse552-act-dann-E) (seed 0); diagnosis [-act-only-C](https://huggingface.co/Autobrik/ecse552-act-only-C); references: [-act-stochastic](https://huggingface.co/Autobrik/ecse552-act-stochastic), [-act-deterministic-proprio](https://huggingface.co/Autobrik/ecse552-act-deterministic-proprio) |
| IDM checkpoints | (b) `idm_turned`, seeds 0-2: [ecse552-idm](https://huggingface.co/Autobrik/ecse552-idm) |
| Training curves | W&B `mu-robotics/ecse552` |

Each collection records every seed, the scene and the expert's deliberate detours
(`manifest.json`, `initial_states.csv`). Target actions are for the oracle (d) and evaluation
only (R1); simulator state is never a model input (R3).

### Collections

Watch any episode in the browser with the visualizer (front, side and wrist cameras, actions
and states).

| Collection | Episodes (`.npz`, training data) | LeRobot copy | Visualizer |
|---|---|---|---|
| source, 300 demos | [folder](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-block/tree/main/source-deterministic-n300-seed0) | [dataset](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-source) | [watch](https://huggingface.co/spaces/lerobot/visualize_dataset?path=%2FAutobrik%2Fecse552-ocbench-source%2Fepisode_0) |
| source, 50 held-out demos | [folder](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-block/tree/main/source-deterministic-test-n50-seed50000) | [dataset](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-source-test) | [watch](https://huggingface.co/spaces/lerobot/visualize_dataset?path=%2FAutobrik%2Fecse552-ocbench-source-test%2Fepisode_0) |
| source, turned grasp (IDM only) | [folder](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-block/tree/main/source-turned-n100-seed600000) | [dataset](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-source-turned) | [watch](https://huggingface.co/spaces/lerobot/visualize_dataset?path=%2FAutobrik%2Fecse552-ocbench-source-turned%2Fepisode_0) |
| A (blue cube) | [folder](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-block/tree/main/A-deterministic-n200-seed100000) | [dataset](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-A) | [watch](https://huggingface.co/spaces/lerobot/visualize_dataset?path=%2FAutobrik%2Fecse552-ocbench-A%2Fepisode_0) |
| B (red 9x6x6) | [folder](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-block/tree/main/B-deterministic-n200-seed200000) | [dataset](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-B) | [watch](https://huggingface.co/spaces/lerobot/visualize_dataset?path=%2FAutobrik%2Fecse552-ocbench-B%2Fepisode_0) |
| C (red 9x7x6) | [folder](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-block/tree/main/C-deterministic-n200-seed300000) | [dataset](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-C) | [watch](https://huggingface.co/spaces/lerobot/visualize_dataset?path=%2FAutobrik%2Fecse552-ocbench-C%2Fepisode_0) |
| D (blue 9x7x6) | [folder](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-block/tree/main/D-deterministic-n200-seed400000) | [dataset](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-D) | [watch](https://huggingface.co/spaces/lerobot/visualize_dataset?path=%2FAutobrik%2Fecse552-ocbench-D%2Fepisode_0) |
| E (red 6x9x6, turned grasp) | [folder](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-block/tree/main/E-deterministic-n200-seed500000) | [dataset](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-E) | [watch](https://huggingface.co/spaces/lerobot/visualize_dataset?path=%2FAutobrik%2Fecse552-ocbench-E%2Fepisode_0) |
| source with the augmentation of (e), 20 episodes | - | [dataset](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-source-augmented-sample) | [watch](https://huggingface.co/spaces/lerobot/visualize_dataset?path=%2FAutobrik%2Fecse552-ocbench-source-augmented-sample%2Fepisode_0) |
| A (blue cube) with the IDM pseudo-labels (`idm_turned`, seed 0) | [labels](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-block/tree/main/labels/A-deterministic-idm_turned-seed0) | [dataset](https://huggingface.co/datasets/gonmillan/ecse552-ocbench-A-idm_turned-seed0) | [watch](https://huggingface.co/spaces/lerobot/visualize_dataset?path=%2Fgonmillan%2Fecse552-ocbench-A-idm_turned-seed0%2Fepisode_0) |
| D (blue 9x7x6) with the IDM pseudo-labels (`idm_turned`, seed 0) | [labels](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-block/tree/main/labels/D-deterministic-idm_turned-seed0) | [dataset](https://huggingface.co/datasets/gonmillan/ecse552-ocbench-D-idm_turned-seed0) | [watch](https://huggingface.co/spaces/lerobot/visualize_dataset?path=%2Fgonmillan%2Fecse552-ocbench-D-idm_turned-seed0%2Fepisode_0) |
| E (red 6x9x6, turned grasp) with the IDM pseudo-labels (`idm_turned`, seed 0) | [labels](https://huggingface.co/datasets/Autobrik/ecse552-ocbench-block/tree/main/labels/E-deterministic-idm_turned-seed0) | [dataset](https://huggingface.co/datasets/gonmillan/ecse552-ocbench-E-idm_turned-seed0) | [watch](https://huggingface.co/spaces/lerobot/visualize_dataset?path=%2Fgonmillan%2Fecse552-ocbench-E-idm_turned-seed0%2Fepisode_0) |

In the pseudo-label copies, `action` is the IDM's label of each step and `true_action` the
expert's true absolute target, side by side to see the label error (for example the full
wrist turns of E, episode 95). For viewing only: never train on them (R1).

**Pseudo-labels** (the IDM → policy interface): a folder with one `episode_XXXXX.npy` per
target episode, shape (T, 7) float32, the **absolute targets** ACT trains on (six joint
positions and the gripper opening in [0, 1], as `actions.to_absolute` returns; T =
`length`), plus `labels.json` (collection, IDM checkpoint, commit). The exporter then never
reads those episodes' stored actions or states (R1, R3). Upload the folder to the dataset
repository as `labels/<name>/` and point a config's `[[targets]] actions` at it
(`configs/act_idm_A.toml`; `{seed}` in the path is the training seed, `max_label_step` drops
episodes whose labels jump).

## Decisions that differ from the proposal

| Topic | Decision | Proposal |
|---|---|---|
| Control | 10 Hz, at most 200 steps; ACT chunk 20 (2 s) | 50 Hz, chunk 25 |
| Execution | temporal ensembling (ACT); open loop gives 41% vs 98% | chunks open loop |
| Actions | absolute joint targets (ACT); OCBench deltas computed by the low-level controller | joint increments |
| Goal / success | 12 cm gray square; cube inside, resting, released, still for 1 s | within 4 cm |
| Initial state | cube in a 20 x 20 cm area, yaw fixed at 0; fixed arm pose | OCBench defaults |
| Expert | OCBench's, without deliberate detours, at fixed speed and without 90° grasp turns (changed after the 100-demo result; R2 stays at 300); blocks grasped across their width (C, D: 2 cm higher) | OCBench's, adapted per object |
| Baseline policy | original ACT code; checkpoint chosen on validation rollouts | own ACT, fixed steps |
| R6 | inference < 100 ms per call (measured 10 ms) | < 0.5 s per chunk |

## Next steps

| Step | Owner |
|---|---|
| Instructor's feedback on the proposal ([checklist](docs/guidelines.md#instructors-feedback-on-the-proposal)): label error per phase; confidence intervals for R4 and R5; one established action-free method (iterative BCO) | Team |
| Colour jitter on the IDM (comparison arm in [dann.md](docs/experiments/dann.md)) | Team decision |
| Augmentation (e): review the settings in [augmentation.md](docs/experiments/augmentation.md) | Gonzalo |
| Report and slides: follow [guidelines.md](docs/guidelines.md); red `\todo{}` for (c), contributions, conclusion; who presents what | Team |
| LAPA (h): protocol and code ready ([lapa.md](docs/experiments/lapa.md)); approve the budget and launch on Modal | Team |

## Collaborating

- Work on `main`; run `uv run pytest` and `uv run ruff check src scripts tests` before pushing.
- Simulator changes go to the OCBench fork (`third_party/ocbench`, `master`) first; ACT stays
  unmodified (`third_party/act`).
- Data in `data/`, runs in `outputs/` (not in Git); publish on Hugging Face.
- Log generative-AI use in [`docs/ai-use-log.md`](docs/ai-use-log.md).

## Layout

```
src/action_free/   collect, objects, initial_states, actions, act_original, evaluate, data, replay, idm, bco, lapa
scripts/           collect, replay, view, upload (npz, LeRobot), modal_train, modal_train_idm, modal_train_lapa, train_idm, train_lapa, export_labels, export_lapa_labels, trace_labelers, evaluate_idm, evaluate_decoder, select, evaluate, diagnose, play_policy, render, make_report_figures
configs/           data.toml (seeds, protocol, dataset revision), act_deterministic.toml (a), act_oracle_{A,B,C,D,E}.toml (d), act_augment.toml (e), act_idm_{A,D,E,E_nofilter}.toml (b), act_only_C.toml (diagnosis), act_source_turned.toml (control), laq.toml, lapa_g.toml and act_lapa_{A,D,E}.toml (h), references
third_party/       ocbench (fork), act (original), lapa (official LAPA, MIT: the LAQ model code)
docs/              proposal, report, presentation, experiments, research
```

Documents: `make` builds the NeurIPS-style proposal and report (latexmk, pandoc);
`uv run --with matplotlib python scripts/make_report_figures.py` redraws the report figures
from the downloaded runs. Parts the team must fill are red `TODO`s in the report. Report due
December 6 ([requirements](docs/course-requirements.md)).
