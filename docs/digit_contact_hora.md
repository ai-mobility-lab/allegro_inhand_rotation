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
| `21:25` | Contact coverage fraction in `[0, 1]` for each pad |

Finger order is `env.asset.fingertipLinkNames`: index, middle, ring, thumb.
Forces are filtered against the manipulated object, excluding ground/hand
contacts and tangential friction. Coverage uses only the target object's geometry
and poses, independently of the force threshold.

The 96 policy observations and 30-by-32 proprioceptive history are unchanged.
Stage 1 uses the contact features through the privileged encoder. Stage 2 actions
depend only on proprioception; its frozen teacher needs all 25 privileged values
during adaptation training. Stage 2 inference needs no privileged inputs.
**Train a new stage 1 checkpoint:** previous 9- or 21-input privileged encoders
are incompatible with this task's 25-input encoder.

## Camera-free coverage

At startup, a 16-by-16 grid of rays samples the +X-facing active surface of each
DIGIT elastomer collision mesh, excluding a 1 mm border, back, and side faces.
Samples are weighted by surface area (inverse projected face-normal component).
At each evaluation, a GPU Warp kernel transforms them from pad link coordinates
to the object's link coordinates and evaluates signed distances. Randomized COM
positions do not change the geometric frame.

For pad `i`, coverage is `sum(weight[j] * (distance[j] <= tolerance))`.
Distances are negative inside. The default 0.2 mm tolerance includes a small
near-contact band. Primitive spheres, boxes, and finite cylinders use analytic
distances. Mesh objects use a 128-cubed signed-distance grid built once at startup
from closest-surface queries with generalized winding numbers. Each step uses
trilinear interpolation on the GPU, including URDF mesh scale and per-environment
randomized scale. Each distinct mesh grid uses about 8 MiB of GPU memory.

This is an approximate geometric footprint, not a simulation of deforming gel.
Mesh queries use the source surface supplied to MeshConverter; PhysX's generated
convex decomposition may differ. Grid interpolation also approximates the surface;
increase `meshSdfResolution` for smaller geometric features. Winding numbers
tolerate small scan holes, but
strongly open or malformed meshes can still produce inaccurate inside/outside
classification. Calibrate the tolerance and depth limit against representative
contacts and dataset-collection tactile images before a long training run.

## Reward

The existing rotation reward and penalties receive three additional terms:

```text
+ fingertipContactRewardScale * number_of_contacting_pads
+ fingertipAreaRewardScale * sum(four_coverage_fractions)
- fingertipPenetrationPenaltyScale * sum(four_excess_penetration_values)
```

A pad counts for the first term when its filtered force magnitude exceeds
`env.contact.forceThreshold` (1 N by default). The area term is independent of
force. Both bonus scales default to 0.1, so each bonus is between 0 and 0.4 per
step. The penetration penalty discourages increasing coverage through excessive
overlap. Per pad it is the surface-weighted mean of
`max(-distance - maxPenetrationDepth, 0) / maxPenetrationDepth`.
The default depth limit is 3 mm and the positive penalty scale is 0.1;
these are initial tuning values, not calibrated gel parameters.

Configuration is in `configs/task/LeftAllegroHandDigitContactHora.yaml`:

- `env.contact.coverage.gridResolution`: samples per projected pad axis.
- `env.contact.coverage.meshSdfResolution`: samples per axis in cached mesh SDF grids.
- `env.contact.coverage.surfaceMargin`: excluded pad border, in metres.
- `env.contact.coverage.distanceTolerance`: near-contact tolerance, in metres.
- `env.contact.coverage.maxPenetrationDepth`: penalty threshold, in metres.
- `env.reward.fingertipAreaRewardScale`: area bonus multiplier.
- `env.reward.fingertipPenetrationPenaltyScale`: subtracted penalty multiplier.

Logged means: `fingertip_coverage`, `fingertip_coverage_{index,middle,ring,thumb}`,
`fingertip_area_reward`, `fingertip_penetration_penalty`,
`fingertip_contact_count`, and `fingertip_contact_reward`.
Coverage is recomputed after resets for observations, so a terminal state's
contact footprint cannot leak into the next episode's privileged inputs.

## Training

Install `hora_isaaclab_requirements.txt` in the IsaacLab environment (surface
sampling uses `trimesh` and `rtree`; Warp is provided by IsaacLab).

```bash
bash scripts/train_s1.sh 0 42 area_run \
  task.env.reward.fingertipAreaRewardScale=0.1

bash scripts/train_s2.sh 0 42 area_run \
  task=LeftAllegroHandDigitContactHora \
  train.ppo.output_name=LeftAllegroHandDigitContactHora/area_run \
  checkpoint=outputs/LeftAllegroHandDigitContactHora/area_run/stage1_nn/best.pth
```

Geometry regression tests run without launching Isaac Sim:

```bash
python tests/test_contact_coverage.py
```
