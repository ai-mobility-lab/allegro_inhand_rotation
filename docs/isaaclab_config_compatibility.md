# IsaacGym → IsaacLab configuration compatibility

The repository uses IsaacLab 2.3.2 (`isaaclab.sim.SimulationCfg` and `PhysxCfg`).
The YAML files remain the HORA/Hydra user interface; they are translated by
`hora/tasks/isaaclab/sim_cfg.py` and `build_hora_env_cfg`. They are not direct
serializations of IsaacLab configclasses. All task variants inherit the shared
physics settings from `configs/task/AllegroHandHora.yaml`.

The 2026-12-02 cleanup removes unused IsaacGym options and separates scene-wide
physics from per-asset properties. It preserves the effective physics values,
control timing, environment counts, and the increased patch buffer capacity.

## Current settings and old equivalents

Paths below are relative to `task`, except where marked **root**.

| Old setting | Current setting / behavior |
| --- | --- |
| **root** `pipeline`, `sim.use_gpu_pipeline`, `sim.physx.use_gpu` | Use **root** `sim_device=cpu` or `sim_device=cuda:N`. This sets `SimulationCfg.device` and the training/grasp `AppLauncher` device. |
| **root** and task `physics_engine` | Removed. These environments use IsaacLab's PhysX backend; there is no Flex selector. |
| **root** `graphics_device_id` | Removed from configs and Python factory/builder arguments; it was unused. Rendering is configured by `AppLauncher`. |
| **root** `solver_type` | `sim.physx.solver_type` (0 = PGS, 1 = TGS). |
| **root** / `sim.physx.num_threads`, `num_subscenes` | Removed; the adapter did not apply these IsaacGym options. |
| `sim.physx.num_position_iterations` | `sim.articulation_props.solver_position_iteration_count`, applied to the hand's `ArticulationRootPropertiesCfg`. |
| `sim.physx.num_velocity_iterations` | `sim.articulation_props.solver_velocity_iteration_count`, applied to the hand. |
| `sim.physx.contact_offset`, `rest_offset` | `sim.collision_props.contact_offset`, `rest_offset`, applied to hand/object `CollisionPropertiesCfg`. |
| `sim.physx.max_depenetration_velocity` | `sim.rigid_props.max_depenetration_velocity`, applied to hand/object `RigidBodyPropertiesCfg`. |
| `sim.physx.max_gpu_contact_pairs` | Use `sim.physx.gpu_max_rigid_contact_count`. The old field was ignored by the IsaacLab adapter, so saved values are **not** automatically converted. |
| `sim.physx.default_buffer_size_multiplier` | Removed. Configure explicit IsaacLab buffer capacities; there is no multiplier in this adapter. |
| `sim.physx.contact_collection` | Removed. Contact reporting uses activated contact sensors and `ContactSensorCfg`. |
| `sim.substeps` | Removed; the adapter already ignored it. `sim.dt` is the physics timestep; `env.controller.controlFrequencyInv` maps to IsaacLab `decimation`. |
| `sim.up_axis` | Removed. This task uses Isaac Sim's Z-up convention. |
| `env.aggregateMode` | Removed; no IsaacGym aggregate construction is used. |
| `env.enableCameraSensors` | Removed; it was unused. Camera-based evaluation/collection tools use AppLauncher `--enable_cameras` and explicit sensor configs. |
| `env.enableDebugPlots`, `enableActionRecording` | Removed; neither was read by the IsaacLab task. |

`sim.physx.bounce_threshold_velocity` remains a scene-wide `PhysxCfg` value.
`sim.articulation_props.enabled_self_collisions=True` exposes the previously
hardcoded hand setting. Gravity remains disabled on the hand and enabled on
the object by the builder.

Active HORA fields such as `numEnvs`, `envSpacing`, `episodeLength`,
`controlFrequencyInv`, `clipObservations`, and `clipActions` are retained. The
builder/wrapper uses them for scene sizing, episode duration, decimation, and
policy input/output clipping; they are not unused simulator flags.

## Command-line examples

```bash
# Same environment count, using the new property paths.
bash scripts/train_s1.sh 0 42 my_run \
  task.env.numEnvs=40960 \
  task.sim.physx.solver_type=1 \
  task.sim.articulation_props.solver_position_iteration_count=8 \
  task.sim.collision_props.contact_offset=0.002 \
  task.sim.rigid_props.max_depenetration_velocity=1000.0

# Explicit CPU physics (RL can still use its separately configured device).
python gen_grasp.py task=LeftAllegroHandDigitGrasp sim_device=cpu headless=True
```

Removed paths are no longer valid ordinary Hydra overrides against fresh
repository configs. Replace them using the table instead of adding them back
with `+`. In particular, replace `pipeline=cpu` with `sim_device=cpu` and
`solver_type=1` with `task.sim.physx.solver_type=1`.
The visualization scripts drop their redundant `pipeline=gpu`; the multi-GPU
grasp script uses `sim_device=cpu` to retain its previous CPU physics selection.

## Older saved run configs

Evaluation and dataset tools continue to load the saved training config. The
parameter adapter now requires the current schema: legacy parameter lookups,
CPU-pipeline overrides, and implicit defaults for mapped physics fields have
been removed. Missing required blocks or fields raise a missing-key error.

Migrate any additional old snapshots using the table above before loading them.
Set `sim_device` explicitly, move per-asset properties into their current
blocks, and supply explicit contact/patch capacities (currently 8388608 and
2097152 in the repository configs). `use_gpu_pipeline` no longer controls device
selection. The original IsaacGym behavior of removed fields is not restored;
when porting an actual IsaacGym experiment with `substeps>1`, explicitly choose
`dt` and decimation to preserve its control timestep.

Capacities are counts, not bytes, and are set when the scene is created. Restart
simulation after changing them. See [large-batch buffer troubleshooting](digit_contact_hora.md#physx-patch-buffer-overflow-with-large-environment-batches).

## Local output migration (2026-12-02)

Migrated 49 composed configs under `outputs/`, including saved training configs,
evaluation configs, and queued preflight configs, to the current property layout.
The 20 YAML files inside historical `backup/` and `source_snapshot/` directories
were preserved with their archived source code.

Rewards, observations, assets, randomization, control timing, environment counts,
and training settings were preserved. The migrated configs explicitly use
8388608 contact slots and the current 2097152 patch slots. Comparing all 49
before/after configs with the installed IsaacLab classes confirmed that the
patch capacity increase from 163840 was the only effective physics-config change.
All migrated YAML files resolve successfully, and a second migration would
leave their values unchanged. Checkpoints and logs were not modified.

Original files are stored in
`outputs/_config_migration_backups/20261202_132022/original_configs.tar.gz`.
The adjacent `manifest.json` lists each migrated path, its original and migrated
SHA-256 checksums, and the unchanged archived YAML files. Archive member paths
are relative to the repository root. To restore all original configs from that
root (overwriting the migrated files), run:

```bash
tar -xzf outputs/_config_migration_backups/20261202_132022/original_configs.tar.gz
```

Restored originals use the old schema and must be migrated again before use
with the current adapter.

## References

IsaacLab's [IsaacGymEnvs migration guide](https://isaac-sim.github.io/IsaacLab/v2.1.0/source/migration/migrating_from_isaacgymenvs.html)
describes device selection, decimation, and the move to per-asset properties.
The [PhysxCfg API](https://isaac-sim.github.io/IsaacLab/v2.1.0/source/api/lab/isaaclab.sim.html#isaaclab.sim.PhysxCfg)
describes the explicit buffer capacities. The mappings above reflect this
repository's adapter and the installed IsaacLab 2.3.2 property classes.
