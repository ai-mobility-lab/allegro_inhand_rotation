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
parent run directory. In each directory it checks `train.algo` (or
`task.train.algo` if absent) for `PPO` with `--stage 1` (default) or
`ProprioAdapt` with `--stage 2`. Both snapshots can share a run directory.
If multiple snapshots match the same stage in one directory or no match is
found, discovery stops with an error. Use
`--training_config /path/to/config_<training-run>.yaml` to bypass discovery.
If provided, `--task` must match the snapshot's task.

To evaluate all `best.pth` checkpoints under
`outputs/LeftAllegroHandDigitContactHora`, excluding any directory with `backup`
in its name, use the batch launcher:

```bash
bash scripts/eval_all_best.sh --dry-run
bash scripts/eval_all_best.sh
```

To evaluate only observation variants, use:

```bash
bash scripts/eval_obs_variants.sh --dry-run
bash scripts/eval_obs_variants.sh
```

This wrapper selects run names containing an underscore-delimited `obs` token,
optionally followed by digits, such as `_obs4_`, `_obs2_`, `_obs0_`, or `_obs_`.
It includes both stages' `best.pth` checkpoints, excludes backup folders, and
uses the same settings, GPU recovery, and result layout as the main launcher.
It also accepts `--num-envs`, `--num-processes`, GPU IDs, and `--retry-from` to limit a retry batch
to observation variants.

The default is GPU **0**. The imported December 25 batch's USDRT logs explicitly
reject `cuda:1`, while all 18 completed evaluations used `cuda:0`. Explicit IDs
such as `0 1` still enable parallel workers for installations that support them. Leave
`CUDA_VISIBLE_DEVICES` unset; the launcher passes each GPU index through
IsaacLab's `--device cuda:N`. By default, each selected GPU runs one evaluation
at a time. Set `--num-processes N` to choose the **total** concurrent evaluation
limit. Workers are assigned to the GPU list round-robin, so multiple workers
can share a GPU. For example:

```bash
# Two evaluations concurrently on GPU 0:
bash scripts/eval_obs_variants.sh --num-processes 2
bash scripts/eval_failed.sh --num-processes 2
bash scripts/eval_all_best.sh --num-processes 2

# Four evaluations total, two per GPU (on installations supporting cuda:1):
bash scripts/eval_all_best.sh --num-processes 4 0 1
```

Each process uses its own `--num-envs` environments and writes a separate
checkpoint's results. For example, two processes at the default 25 environments
run 50 environments in total. The launcher starts fewer workers if fewer
checkpoints are selected. Both stages are included, using each
checkpoint's saved object and grasp-cache settings and the override
`task.env.reset_height_threshold=0.590`. Other evaluation settings retain
`eval.sh` defaults (25 environments, 100 episodes, 600 steps). Use `--num-envs 4`
to reduce memory demand if needed; this changes environment/episode allocation
and can change sampled trajectories, so it is not applied automatically.

Each invocation saves results in
`outputs/evaluation/results/batch_<timestamp>_<pid>/stage<N>/<run>/`, preserving
existing evaluations. Per-checkpoint logs are in the batch's
`logs/stage<N>/<run>.log`. Completion requires a `summary.json` with
`status=complete` and all requested episodes, even if the process exits zero.
The launcher retries killed/OOM processes, unsupported-device errors, and zero
exits without complete reports **once on GPU 0**, after all workers have exited.
When USDRT rejects a device, its remaining assigned jobs are also deferred to
GPU 0. Fallback outputs and logs use the same layout under the new batch's
`retry_gpu0/` directory. These recovery attempts run sequentially, even with
`--num-processes`, to reduce contention after a failure. A device rejected by
USDRT is disabled for all workers sharing it; already-running jobs may finish.
Configuration errors are not
automatically retried; repair the config first. A nonzero final exit means at
least one checkpoint still lacks a complete report.

To retry only incomplete jobs from the imported batch:

```bash
bash scripts/eval_failed.sh --dry-run
bash scripts/eval_failed.sh
```

This wrapper selects `batch_20261225_013302_3808681` by default. To select a
different batch, including a subsequent retry batch:

```bash
bash scripts/eval_failed.sh --retry-from outputs/evaluation/results/batch_OTHER
```

The selector checks original and fallback reports, excludes completed jobs,
and reconstructs checkpoint paths relative to this checkout, so imported
`/home/changsik/...` paths are not used. Run it on the host containing the
checkpoints and repaired training configs. Missing local checkpoints remain
listed and are reported as failures rather than silently dropped. Each retry
invocation creates a fresh batch; it does not modify the source batch. Point a
later retry at the newest batch to avoid repeating jobs recovered there.

`checkpoints.txt` records all scheduled jobs, including those not yet launched
when a new batch is interrupted. Legacy batches without a manifest are inspected
through their logs and reports; jobs with neither cannot be inferred. The status
helper uses standard-library Python 3, without importing IsaacLab. A dry run
prints commands without starting IsaacLab or creating output directories.

See the [December 25 batch analysis](evaluation_batch_20261225.md) for the
failure list and evidence behind the GPU-0 default.

The hand URDF and grasp-cache name also come from that snapshot. DIGIT training
supports `task.env.asset.handVariant=custom` (default) or `neuralfeels`, with
separate caches for the two thumb-tip orientations. See the
[hand selection and collection instructions](../scripts/dataset_collection/README.md#select-a-hand-for-grasp-generation-and-training).
Evaluation needs no additional hand option: it prints the saved asset/cache and
records them as `hand_asset` and `grasp_cache_name` in `summary.json` metadata.
Existing `allegro_digit_left` caches belong to NeuralFeels. Custom hands use
`allegro_digit_left_custom` caches; older custom-hand snapshots using the generic
prefix are corrected in memory and require matching custom caches. Source
snapshots and existing cache files are not modified.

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

## Selecting the training rotation direction

Set `env.reward.rotationDirection` in `configs/task/AllegroHandHora.yaml`, which
the hand task variants inherit, or pass `task.env.reward.rotationDirection=1`
as a training Hydra override. Allowed values are `-1` (clockwise about world −Z,
the default) and `1` (counterclockwise about world +Z), viewed from above (+Z
looking toward the origin). For example, in the training Python environment:

```bash
bash scripts/train_s1.sh 0 42 pear_ccw task.env.reward.rotationDirection=1
bash scripts/train_s2.sh 0 42 pear_ccw task.env.reward.rotationDirection=1
```

Use the same direction for stage 2 as for its stage-1 teacher. The direction is
saved in the training YAML snapshot. It controls the rotation reward and the
direction-dependent contact/friction rewards; it is fixed for the run, not a
policy input for switching direction at inference time. Train or fine-tune a
policy for the selected direction.

`evaluate_policy.py` reads this setting from the saved training snapshot and
uses it for both environment rewards and signed rotation metrics. Old snapshots
without the setting retain `-1`, regardless of the current repository YAML.
The evaluator prints the selected target and records `rotation_direction` and
`rotation_axis_world` in `summary.json` metadata. Explicit evaluation overrides
(`-- ++task.env.reward.rotationDirection=1`) change the reward/measurement
direction, but do not change the behavior learned by the checkpoint.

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

By default, the grasp-cache directory follows `task.env.object.type`. To evaluate
a different object while keeping the training object's grasp cache, explicitly
set `task.env.grasp_cache_object_type` to the object type in the saved training
configuration. For example, append these overrides to the evaluation command:

```bash
    -- task.env.object.type=ycb_006_mustard_bottle \
       ++task.env.grasp_cache_object_type=ycb_016_pear
```

This loads the mustard-bottle asset with initial hand joint positions and object
poses from `cache/ycb_016_pear/`. The cache filename prefix and scale selection
are unchanged. Omit the cache-object override for the usual matching-object case.
Transferred grasps may intersect or fail to hold the new geometry.

## Metrics

All statistics are computed **across completed episodes**. The standard mean
weights each episode equally; contact ratio also has a length-weighted mean.
A drop or timeout completes an episode. Terminal steps are measured
before IsaacLab auto-resets; the initial reset frame is excluded.

| Field | Definition |
| --- | --- |
| `episode_length_steps` | Number of executed control steps, including the terminal step. |
| `episode_length_seconds` | Control steps multiplied by the simulator's control timestep. |
| `rotations` | Sum of successive object quaternion rotation increments projected onto the configured world Z direction (`rotationDirection`), divided by 2π. Signed, fractional net turns in the task's rewarded direction; reverse motion subtracts. No reward clipping or integer rounding. |
| `contact_mask_ratio` | Number of finger mask images with **at least 1%** active pixels, divided by all finger mask images in that episode. A value of 0.25 means 25% of images qualify. |

The contact ratio summary also includes `length_weighted_mean`, calculated as
`mean(contact_mask_ratio * episode_length_steps / max_episode_steps)`.
Each episode's weight is its length relative to the commanded `--episode_steps`
limit, recorded as `max_episode_steps`. The scaled values are averaged over
completed episodes, so early drops reduce this metric. For example, with a
commanded limit of 4 steps, episodes of 1 and 3 steps with contact ratios of 0
and 1 have an equal-weight mean of 0.5 and a length-weighted mean of 0.375.
With no completed episodes, the
length-weighted mean is null.

The contact ratio summary includes `truncated_mean`: the arithmetic mean of
`contact_mask_ratio` over episodes with `truncated=True`, weighting each selected
episode equally. Episodes with both `terminated=True` and `truncated=True` are
included (a drop at the timeout). The existing `truncated_episodes` field gives
the number of selected episodes. With no truncated episodes, this mean is null
in JSON and blank in CSV.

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
  checkpoint, seed, and measurement settings, plus `length_weighted_mean` and
  `truncated_mean` under `metrics.contact_mask_ratio`.
- `summary.csv`: metric, min, max, mean, length_weighted_mean, and truncated_mean
  columns. The last two columns are populated only for contact_mask_ratio.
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
