# Policy evaluation with tactile contact metrics

`scripts/evaluate_policy.py` runs a finite evaluation for stage 1 (PPO) or
stage 2 (ProprioAdapt). It supports `LeftAllegroHandDigitHora` and
`LeftAllegroHandDigitContactHora` with a matching checkpoint. Every attempted
episode counts, including early object drops. Unlike the dataset collectors,
the evaluator does not discard failures or retry until an episode succeeds.

From the repository root, using your IsaacLab installation:

```bash
bash ~/lib/IsaacLab/isaaclab.sh -p scripts/evaluate_policy.py \
    --enable_cameras --headless \
    --task LeftAllegroHandDigitContactHora --stage 1 \
    --checkpoint outputs/LeftAllegroHandDigitContactHora/ycb_016_pear_gq_21_obs/stage1_nn/best.pth \
    --num_envs 4 --num_episodes 100 --episode_steps 600 \
    --output_dir outputs/evaluation/pear_stage1 \
    -- task.env.object.type=ycb_016_pear
```

For stage 2, use `--stage 2` and the corresponding `stage2_nn/best.pth`
checkpoint. The evaluator loads the **saved training configuration**, searching
for `config.yaml` or `config_*.yaml` first beside the checkpoint, then in its
parent run directory. Model and task settings come from that snapshot.
If multiple snapshots exist in the selected directory, or the snapshot is stored
elsewhere, specify `--training_config /path/to/config_<training-run>.yaml`.
Missing or ambiguous snapshots produce an error rather than silently choosing
different training settings. `--task` is optional; when provided it must match
the snapshot's task.

Network dimensions, reward settings, and object/grasp-cache settings come from
that snapshot. Evaluation disables `randomizeMass`, `randomizeCOM`,
`randomizeFriction`, `randomizePDGains`, and `randomizeScale`, matching dataset
collection. Both use `task.env.baseObjScale=0.8` by default.
`task.env.forceScale` and
`task.env.randomForceProbScalar`, which the training scripts override, use the
current task YAML defaults instead (currently both zero, disabling random force
disturbances). Saved observation-noise and force-decay settings are retained.
Pass explicit Hydra overrides after `--` to change settings, including
re-enabling disturbances with `task.env.forceScale=2 task.env.randomForceProbScalar=0.25`.
For example,
`task.env.randomization.randomizeMass=False`. Use `--num_envs` for parallelism
(default: 1). This argument, the requested horizon, and the inference stage take
precedence over Hydra overrides. Four DIGIT cameras are rendered per environment,
so memory grows with the environment count; start with a small count such as 4.
`eval_s1.sh`/`eval_s2.sh` still run the original indefinite, camera-free playback.

`--num_episodes` is the **total across all environments**. Episodes are assigned
evenly in advance, with any remainder assigned to the lowest environment IDs.
For example, 10 episodes on 4 environments uses quotas `[3, 3, 2, 2]`. Each
environment has independent counters and resets. Evaluation waits for every
assigned episode, so short failures do not crowd out longer successful episodes.
Environments that finish their quotas continue simulating but are no longer
recorded. If there are more environments than episodes, extra environments have
zero quota; using no more environments than episodes avoids wasted rendering.

Every environment uses the same fixed object multiplier, 0.8, without scale jitter.
The multiplier is applied on top of the URDF mesh scale: a URDF scale of 1.2
therefore gives an effective scale of 0.96 relative to the raw mesh. Initial grasps
are still resampled per episode, all from the matching fixed-scale grasp cache
(`cache/<object>/<grasp_cache_name>_grasp_50k_s08.npy`). If that cache is missing,
generate grasps for the requested scale; caches for other scales are not substituted.
Explicit Hydra overrides can change the fixed scale or re-enable scale randomization.

## Metrics

All statistics are computed **across completed episodes**, weighting each episode
equally. A drop or timeout completes an episode. Terminal steps are measured
before IsaacLab auto-resets; the initial reset frame is excluded.

| Field | Definition |
| --- | --- |
| `episode_length_steps` | Number of executed control steps, including the terminal step. |
| `episode_length_seconds` | Control steps multiplied by the simulator's control timestep. |
| `rotations` | Sum of successive object quaternion rotation increments projected onto world −Z, divided by 2π. Signed, fractional net turns in the task's rewarded direction; reverse motion subtracts. No reward clipping or integer rounding. |
| `contact_mask_ratio` | Number of finger mask images with **at least 1%** active pixels, divided by all finger mask images in that episode. A value of 0.25 means 25% of images qualify. |

Each of the four finger images counts separately, so an N-step episode contains
4N mask images. A contact pixel requires finite positive tactile depth and
`nominal_depth - depth > tactile_mask_eps` (default 0.0003 m). Masks use the same
full-image nearest-neighbor resizing as dataset collection: default saved layout
is 240 pixels wide × 320 high. The active-image threshold defaults to 1%, inclusive,
and can be changed with `--min_active_percent`. For uint8 masks, active pixels are
grayscale >127, matching `count_active_tactile_masks.py`. Masks are counted in
memory; no image dataset is written. The no-contact baseline is captured once,
before the first grasp reset.

Rotation increments assume less than 180° of motion between control samples.
The signed net rotation count can be negative. It measures spin about the target
axis rather than counting tilt or total back-and-forth angular travel.

## Saved results

The output directory must be new or empty. If omitted, a timestamped directory
is created under the checkpoint run's `evaluation/` directory.

- `episodes.csv`: one row per completed episode, with `env_id`, the zero-based
  episode index within that environment (`env_episode`), the metrics above,
  qualifying/total mask counts, and termination/timeout flags.
- `summary.json`: min/max/mean for every metric, episode counts, run status,
  checkpoint, seed, and measurement settings.
- `summary.csv`: metric, min, max, and mean columns.
- `config.yaml`: exact, unmodified copy of the selected training snapshot.
- `evaluation_config.yaml`: resolved effective configuration, starting from that
  snapshot, disabling mass/COM/friction/PD-gain/scale randomization and setting
  `baseObjScale=0.8`, restoring the two
  force parameters to task defaults, and applying
  explicit overrides plus evaluation settings (device,
  headless mode, seed, stage, environment count, horizon, checkpoint, test mode,
  and disabled W&B). The source path and explicit overrides are also recorded in
  `summary.json` metadata.

Results are saved after each control step that completes any episodes, and on
normal exit or a caught error/interrupt.
An interrupted episode is excluded; `status` and `completed_episodes` distinguish
partial runs from complete evaluations. A drop exactly at the horizon may have
both termination and timeout flags set.

Run the simulator-independent verification with:

```bash
python3 -m unittest discover -s tests -p 'test_evaluation_metrics.py' -v
```

Configuration tests require Hydra/OmegaConf; run them with IsaacLab's Python:

```bash
bash ~/lib/IsaacLab/isaaclab.sh -p -m unittest discover -s tests -p 'test_evaluation_config.py' -v
```
