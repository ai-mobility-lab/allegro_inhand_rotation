# DIGIT contact rotation task

`LeftAllegroHandDigitContactHora` inherits `LeftAllegroHandDigitHora`, including
its hand asset, objects, randomization, and grasp cache. Training needs no
cameras or `VisuoTactileSensor` instances.

## Observations

The privileged observation has 25 values:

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

The 96 policy observations and 30-by-32 proprioceptive history are unchanged.
Stage 1 uses the contact features through the privileged encoder. Stage 2 actions
depend only on proprioception; its frozen teacher needs all 25 privileged values
during adaptation training. Stage 2 inference needs no privileged inputs.
**Train a new stage 1 checkpoint:** the final four features now represent friction
magnitudes; older 25-input checkpoints have different feature semantics even
though their shapes match. Use the new teacher when training stage 2.

## Reward

The existing rotation reward and penalties receive these additional terms:

```text
+ fingertipContactRewardScale * sum(clamp(normal_force_magnitude_i / forceMax, 0, 1))
+ fingertipFrictionRewardScale * sum(friction_magnitude_i)
```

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

Contact positions are tracked only when the term is enabled. Privileged force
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
