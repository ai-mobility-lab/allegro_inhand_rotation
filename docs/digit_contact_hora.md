# DIGIT contact rotation task

`LeftAllegroHandDigitContactHora` inherits `LeftAllegroHandDigitHora`, including
its hand asset, objects, randomization, and grasp cache. Training needs no
cameras or `VisuoTactileSensor` instances.

## Observations

With `env.hora.privInfoDim=25`, the privileged observation has these values:

| Indices | Values |
| --- | --- |
| `0:9` | Existing object properties |
| `9:21` | World-frame xyz normal contact forces in N for each pad |
| `21:25` | Tangential friction-force magnitude in N for each pad |

Finger order is `env.asset.fingertipLinkNames`: index, middle, ring, thumb.
Both force signals are filtered against the manipulated object, excluding
contacts with the ground and hand. Each pad has a contact sensor with
`track_friction_forces=True`. Friction vectors come from `friction_forces_w`;
the observation uses the norm of each pad's resultant vector. Pairs without
contact contribute zero, including sensor outputs represented by NaN.

Select a named layout with `env.privInfo.contactVariant` and set
`env.hora.privInfoDim` to its matching dimension. A mismatched dimension or
unknown name raises an error before simulation initialization.

| Variant | Dimension | Contact features | Distance target |
| --- | --- | --- | --- |
| `obs0_17` | 17 | Binary mask, force norm > 0.01 N | Elastomer link origin |
| `obs1_17` | 17 | Force norm (N) | Elastomer center |
| `obs2_17` | 17 | Binary mask, force norm > 0.1 N | Elastomer center |
| `obs3_17` | 17 | Force norm (N) | Elastomer link origin |
| `obs4_17` | 17 | Binary mask, force norm > 0.1 N | Elastomer link origin |
| `obs_21` | 21 | Flattened world-frame normal force xyz (N) | None |

The 17-value layouts use `9:13` for contact features and `13:17` for distances.
`obs_21` uses `9:21` for xyz forces grouped by finger. All retain the existing
object values at `0:9` and respect the `privInfo.enableObj*` switches.
Named variants use the fixed thresholds above, independently of
`env.contact.minContactForce`. Centers use `hand.data.body_com_pos_w`, origins
use `hand.data.body_pos_w`, and all distances are measured from
`object.data.root_pos_w`, including pads without contact.

For example, append these overrides to a contact-task training command:

```bash
task.env.privInfo.contactVariant=obs2_17 task.env.hora.privInfoDim=17
```

For vector forces, use `task.env.privInfo.contactVariant=obs_21` together with
`task.env.hora.privInfoDim=21`. Use the same variant for stage 1 and its stage 2
teacher; variants with equal dimensions still have different feature semantics.

To migrate existing saved configs using the observation label in their run folder:

```bash
# Preview all active contact-task runs, then write the changes.
python3 scripts/migrate_contact_priv_info.py
python3 scripts/migrate_contact_priv_info.py --apply
```

An optional directory argument limits migration to one run or another parent
directory. The script finds `config.yaml` and `config_*.yaml` (also `.yml`),
including snapshots beside stage checkpoints, and adds `task.env.privInfo.contactVariant`.
It preserves YAML formatting, comments, object flags, and Hydra interpolations;
each changed file gets an original copy ending in `.priv-info.bak`.
Existing dimensions must match the folder label. Conflicting selectors or
dimensions stop migration before writing. Repeated runs leave migrated files alone.
Directories containing `backup` are excluded unless `--include-backups` is used.
Unlabeled runs and ambiguous older labels such as `obs_17` are skipped: their
contact semantics cannot be inferred from the dimension alone.

With `env.privInfo.contactVariant=null` (the default, also used for saved configs
without the selector), dimension-based behavior is preserved: 9 gives only object
values, 13 adds center distances, 21 adds normal xyz forces, and 25 additionally
adds friction magnitudes. Set `env.hora.privInfoDim=17` for nine object properties
(`0:9`), four binary contact indicators (`9:13`), and four fingertip distances
(`13:17`), in the same
finger order. An indicator is 1 when the pad's object-filtered normal force
magnitude exceeds `env.contact.minContactForce` (default 0.01 N), otherwise 0.
The threshold must be finite and nonnegative. Distances are Euclidean distances
in meters from the object's root position to each elastomer link origin, and
remain available when a pad is not in contact.

The 96 policy observations and 30-by-32 proprioceptive history are unchanged.
Stage 1 uses the contact features through the privileged encoder. Stage 2 actions
depend only on proprioception; its frozen teacher needs the configured privileged
values during adaptation training. Stage 2 inference needs no privileged inputs.
**Train a new stage 1 checkpoint:** in the 25-value layout, the final four features
now represent friction magnitudes; older 25-input checkpoints have different feature semantics even
though their shapes match. Use the new teacher when training stage 2.

## Reward

The existing rotation reward and penalties receive these additional terms:

```text
+ fingertipContactRewardScale * sum(clamp(normal_force_magnitude_i / forceMax, 0, 1))
+ fingertipFrictionRewardScale * sum(friction_magnitude_i)
```

An object fall also adds `env.reward.fallPenaltyScale` once on the terminal
step, when the object's local z position is below `env.reset_height_threshold`.
The default is `-1.0`; use a more negative value for a stronger penalty or `0.0`
to disable it. Timeouts alone do not incur this penalty. The batch mean is
logged as `fall_penalty`. Override it when training with, for example,
`task.env.reward.fallPenaltyScale=-5.0`.

Each pad contributes a continuous contact score from 0 to 1. The score rises
linearly with filtered normal force magnitude and saturates at
`env.contact.forceMax` (0.5 N by default, must be positive). For example, 0.25 N
gives 0.5 and any force at or above 0.5 N gives 1. The summed score ranges from
0 to 4, so the maximum contact reward is `4 * fingertipContactRewardScale`.
The contact bonus is disabled by default (`fingertipContactRewardScale=0.0`).
Normal-force observations remain raw world-frame vectors in N.

The friction reward increases linearly with the sum of per-pad friction
magnitudes, without a threshold or cap. Its default scale is 0.05: four pads
each experiencing 1 N contribute +0.2 per step. This scale is an initial tuning
value; assess it against rotation performance and the logged reward terms.
Observations remain raw magnitudes in N, independent of reward scaling.

Configuration is in `configs/task/LeftAllegroHandDigitContactHora.yaml`:

- `env.reward.fingertipFrictionRewardScale`: nonnegative friction reward multiplier.
- `env.contact.forceMax`: positive normal force magnitude in N at which a pad's score saturates.
- `env.reward.fingertipContactRewardScale`: maximum contact bonus per pad.

Logged means: `fingertip_friction_force`,
`fingertip_friction_force_{index,middle,ring,thumb}` (N),
`fingertip_friction_reward`, `fingertip_contact_score`, and
`fingertip_contact_reward`.

## Training

### Antipodal penalty

`env.reward.antipodalPenaltyScale` adds a continuous penalty at each control step
for the thumb-middle and index-ring pairs. Its default is `-1.0`; set it to
`0.0` to disable it, or a more negative value to increase its weight. Saved
configs without this setting retain their previous behavior (disabled).

Each pair uses the object-filtered average contact positions `p_a`, `p_b`
and normalized inward object normals `n_a`, `n_b`, estimated by negating the
normal forces acting on the pads. With `d = normalize(p_b - p_a)`, it passes if:

```text
dot(n_a, d) >= cos(10 degrees) AND dot(n_b, -d) >= cos(10 degrees)
```

This follows the [collinear antipodal geometry](https://manipulation.mit.edu/clutter.html)
with a configurable `env.antipodal.angleToleranceDeg` (default 10 degrees).
Both contacts must have finite positions/forces, normal-force magnitudes
strictly above `env.antipodal.minContactForce` (default 0.01 N), and contact
positions separated by more than 1 micrometer. Missing contacts fail.
This is a pad-level approximation using average positions and resultant normal
forces, rather than a test of every individual contact in a contact patch.

The worse-aligned endpoint determines each pair's cost, and the better pair
determines the environment's cost:

```text
alignment_pair = min(dot(n_a, d), dot(n_b, -d))
cost_pair = clamp((cos(tolerance) - alignment_pair) / cos(tolerance), 0, 1)
cost = min(cost_thumb_middle, cost_index_ring)
reward = antipodalPenaltyScale * cost
```

The added reward is **zero when either pair passes**. For valid contacts,
the cost rises continuously with cosine alignment error outside the tolerance,
reaching one when the worse endpoint is at least 90 degrees from its intended
direction. An invalid, weak, or coincident contact makes its pair's cost one;
these contact-validity gates remain discrete. With the default scale, reward
ranges from `-1` to `0`, independent of rotation speed. The satisfaction metrics
remain binary diagnostics. Contact-position tracking is enabled when this
penalty or the grasp-quality reward is enabled.
Logged batch means are
`antipodal_penalty`, `antipodal_satisfied`, `antipodal_satisfied_thumb_middle`,
and `antipodal_satisfied_index_ring`.

```bash
bash scripts/train_s1.sh 0 42 antipodal_run \
  task.env.reward.antipodalPenaltyScale=-1.0 \
  task.env.antipodal.angleToleranceDeg=10.0
```

### Grasp COM penalty

Set `env.reward.graspComPenaltyScale` to a negative value to enable contact
tracking and add `graspComPenaltyScale * cost` to the reward. The default
of zero disables the term. Rotation speed and antipodal alignment do not
affect it.

Each pad contributes its average world-frame object contact point from
`contact_pos_w`. A **thumb–middle** or **index–ring** pair defines an infinite
line when both points are finite and more than 1 micrometer apart. Missing
contacts are NaN. The COM comes from `object.data.root_com_pos_w` and includes
the randomized COM offset.

**Both pairs.** With `graspCom.projected=True` (the default), use the unit
normal `n` to both lines when the cross product of their unit directions has
magnitude greater than 0.2. For nearly parallel lines at or below that
threshold, use world +Z instead.

```text
radius = graspCom.objectRadius * per_environment_object_scale
s_i = dot(midpoint_i - COM, n)
cost = clamp(s_0 * s_1 / max(radius**2, 1e-12), 0, 1)
```

The cost is zero when the COM projects between the pair midpoints or onto
either boundary. The world-Z fallback compares midpoint heights, so lateral
motion alone has no effect. Setting `graspCom.projected=False` uses the dot
product of the two shortest COM-to-line vectors in place of `s_0 * s_1`.

**One pair.** Let `v` point from the COM to the closest point on the contact
line. For either projection setting, `cost = clamp(v.z / radius, 0, 1)**2`.
The cost is zero at or below the COM and increases quadratically above it,
reaching one at a vertical separation of one radius.

**No pair.** The cost is one, including when two pads touch the object but
belong to different pairs.

`graspCom.objectRadius` defaults to 0.04 m at object scale 1. For non-spherical
objects, choose a characteristic radius of the unscaled asset. With at least
one line, a nonfinite COM or a nonfinite or nonpositive radius gives zero cost.

The logged batch means are `grasp_com_penalty` (scaled reward contribution),
`grasp_com_valid` (at least one line and valid COM and radius), and
`grasp_com_satisfied` (valid geometry with zero cost).

```bash
bash scripts/train_s1.sh 0 42 grasp_com_run \
  task.env.reward.graspComPenaltyScale=-1.0 \
  task.env.graspCom.objectRadius=0.04
```

### Grasp-quality experiment

The optional `env.reward.graspQualityRewardScale` adds the grasp-quality prior
from [arXiv:2607.12105](https://arxiv.org/html/2607.12105), Eqs. (1)-(3) and
(13)-(14). Each active pad contributes `[I; skew(r)]` to the grasp matrix,
where `r` is its object-filtered average contact position relative to the
object center of mass, in the hand frame and in meters. Non-contacting pads
contribute no columns. The quality is `lambda_min(G @ G.T)`; fewer than three
contacts give zero. This geometric proxy does not impose friction cones.

The added reward is:

```text
centered = quality - epsilon
magnitude_ema = emaDecay * magnitude_ema + (1 - emaDecay) * mean(abs(centered))
scale = clip(targetMagnitude / (1e-6 + magnitude_ema), 0.1, 20)
reward = graspQualityRewardScale * clip(scale * centered, -rewardMax, rewardMax)
```

`env.graspQuality` uses the paper's values: `epsilon=0.0001`, `rewardMax=0.5`,
`targetMagnitude=0.1`, and `emaDecay=0.97`. This vectorized implementation uses
one scalar batch-mean EMA, initialized to zero and retained across episode
resets. A new process reinitializes the EMA; the existing PPO checkpoints do
not save environment state. No rotation multiplier or object-size normalization
is applied. The paper does not specify a numerical outer weight; the experiment
below uses `graspQualityRewardScale=1.0`. Its default is zero for compatibility.

Contact positions are tracked when this term or the antipodal penalty is
enabled. Privileged force
observations and physical friction remain enabled when their reward scales
are zero. Logged means include `grasp_quality`, `grasp_quality_reward`,
`grasp_quality_contact_count`, `grasp_quality_scale`, and
`grasp_quality_magnitude_ema`.

```bash
conda activate env_isaaclab
bash scripts/train_s1.sh 0 42 ycb_016_pear_grasp_quality \
  task.env.reward.graspQualityRewardScale=1.0 \
  task.env.reward.fingertipContactRewardScale=0.0 \
  task.env.reward.fingertipFrictionRewardScale=0.0
```

Install `hora_isaaclab_requirements.txt` in the IsaacLab environment.

```bash
bash scripts/train_s1.sh 0 42 friction_run \
  task.env.reward.fingertipFrictionRewardScale=0.05

bash scripts/train_s2.sh 0 42 friction_run \
  task=LeftAllegroHandDigitContactHora \
  train.ppo.output_name=LeftAllegroHandDigitContactHora/friction_run \
  checkpoint=outputs/LeftAllegroHandDigitContactHora/friction_run/stage1_nn/best.pth
```

### PhysX patch buffer overflow with large environment batches

`Patch buffer overflow detected` means the scene's fixed contact-patch capacity
was exceeded, even if GPU memory is still available. IsaacLab documents this
stream as allocated in pinned host memory. The shared task config now sets
`sim.physx.gpu_max_rigid_patch_count=2097152` (2**21), above IsaacLab's default
163840 (5 * 2**15), and passes it through to `PhysxCfg`. This provides headroom
over the observed requirement of about 333000 patches; the peak still depends
on environment count, collision geometry, and poses reached during training.
`gpu_max_rigid_contact_count` stays at IsaacLab's default 8388608 (2**23).

Restart training to apply the new scene capacity. Keep the same environment
count; if a later run reports a higher requirement, increase the patch count
with a Hydra override, for example:

```bash
bash scripts/train_s1.sh 0 42 large_batch \
  task.env.numEnvs=40960 \
  task.sim.physx.gpu_max_rigid_patch_count=4194304
```

These values are counts, not bytes. The legacy IsaacGym settings
`max_gpu_contact_pairs` and `default_buffer_size_multiplier` have been removed.
Old saved configs must be migrated before loading; see the
[configuration compatibility note](isaaclab_config_compatibility.md).
The sensor's `max_contact_data_count_per_prim` is a separate
capacity and does not fix this scene-level overflow. Check the full training
run for further overflow messages: PhysX can discard overflowing contacts,
which can affect simulation and training results.

References: [IsaacLab PhysxCfg](https://isaac-sim.github.io/IsaacLab/v2.1.0/source/api/lab/isaaclab.sim.html#isaaclab.sim.PhysxCfg)
and [PhysX GPU memory](https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/GPURigidBodies.html#gpu-memory).

### PhysX 64K material limit and independent tactile readings

The old DIGIT spawner created four compliant material prims inside every hand.
At 40960 environments, that alone requested 163840 materials and exceeded
PhysX's 64K material limit. Free GPU memory does not increase this limit.
The spawner now binds a shared material under `/World/PhysicsMaterials`, outside
the cloned environment subtree. Different compliance settings use different
material paths.

With friction randomization enabled, a `prestartup` event builds a fixed pool
of 64 rigid and 64 compliant hand materials. Each hand body independently
selects a friction pair, including across environments. All collision shapes
on that body use the selected pair; the former tensor event sampled per shape.
The pool preserves stiffness 100 and damping 10 for the DIGIT pads. Object
friction still uses IsaacLab's startup material randomizer with 64 buckets.
The number of authored hand materials stays bounded as environment count grows.

This also fixes a separate compliance bug: the previous tensor randomizer
overwrote the material's restitution slot with zero, disabling compliance.
Preserving its negative stiffness encoding was insufficient: a vertical drop
test showed that the tensor setter also lost damping when replacing materials.
Creating the complete materials in USD before simulation avoids both problems.
**Compatibility:** old checkpoints still load, but restored compliant contact
changes the dynamics compared with runs that randomized the pads into rigid
materials. Restart the process to apply these changes.

Material sharing does not share geometry, camera poses, tactile images, or
contact sensor buffers. The scene keeps `replicate_physics=False`. The original
`make_uninstanceable` step on pad colliders remains: without it, the URDF
importer's instanceable collision geometry prevents the initial material
binding from reaching the mesh. That binding issue is separate from sharing a
material's physical properties across environments.

The regression tool uses the production hand, material events, contact sensors,
and dataset TacSL camera rig. A kinematic sphere touches each of the four pads
in environment 0, then environment 1, while environment 2 remains untouched.
It asserts that contact force, tactile depth, and tactile RGB respond only in
the touched environment. Run both with and without friction randomization:

```bash
conda activate env_isaaclab
CUDA_VISIBLE_DEVICES=0 python scripts/tools/check_shared_digit_material.py \
  --headless --device cuda:0 --enable_cameras
CUDA_VISIBLE_DEVICES=0 python scripts/tools/check_shared_digit_material.py \
  --headless --device cuda:0 --enable_cameras --no-friction-randomization \
  --output outputs/shared_digit_material_check_no_randomization

# Larger physics-only check and a separate damping-preservation drop test:
CUDA_VISIBLE_DEVICES=0 python scripts/tools/check_shared_digit_material.py \
  --headless --device cuda:0 --num_envs 128 \
  --output outputs/shared_digit_material_check_128
CUDA_VISIBLE_DEVICES=0 python scripts/tools/check_shared_digit_material.py \
  --headless --device cuda:0 --damping-only
```

Select the physical GPU with `CUDA_VISIBLE_DEVICES` and keep the logical device
at `cuda:0` for the camera/Fabric path. Reports and tactile PNGs are written to
the selected output directory. These checks validate isolation and material
allocation; they do not replace a full-duration 40960-environment training run.

Verified on 2026-12-02 with IsaacLab 2.3.2 / Isaac Sim 5.1:

- Three environments: all eight contact swaps passed for RGB, depth, and force,
  both with and without friction randomization. Untouched RGB images did not
  change; maximum untouched depth change was approximately 0.24 micrometers.
- 128 environments: all eight physics contact swaps passed; 512 pad colliders
  referenced the fixed material pool. Both the 3- and 128-environment randomized
  scenes contained 131 authored physics material prims (including defaults and
  the shared base material). This counts USD prims, not internal PhysX materials
  created by the object randomizer.
- Damping drop test: randomized and unchanged pads produced identical ball
  height trajectories over 350 physics steps.
- Normal contact training environment with the YCB pear: 64 environments ran
  64 control steps with finite observations, rewards, and contact forces.
