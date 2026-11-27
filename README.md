# PlanTUS-avoidant

Transducer placement planning for transcranial ultrasound (TUS) that hits a target region while keeping the focus out of a region to avoid. Useful for optimization of placements for control region targeting. 

> [!WARNING]
> PlanTUS gives heuristic estimates from a simplified focus model. Always validate placements with an acoustic simulation (e.g. k-Plan or BabelBrain), especially the exposure of the avoid region.

An extension of [PlanTUS](https://doi.org/10.1016/j.brs.2025.08.013) (Lueckel, Vijayakumar & Bergmann, 2025). It keeps the PlanTUS pipeline (SimNIBS head model, built-in viewer, exports for k-Plan, Localite, Brainsight and BabelBrain) and adds:

- **Any-part targeting:** the focus may sit anywhere in the target, which suits large targets such as the lateral ventricle. Optional center-of-gravity targeting with avoidance is planned (see Roadmap).
- **An avoid region:** the focus must stay out of it, within a set overlap limit.
- **Candidate maps:** every scalp point is checked with the placement rules and ranked.
- **A live verdict:** the viewer says whether a picked placement will be accepted, and why.

For standard center-of-gravity targeting of a small target, use the original PlanTUS.

> [!NOTE]
> **In active development.** The core target/avoid planning works and is used in the lab, but new features are on the way (see [Roadmap](#roadmap)), and settings or output names may still change between versions. Feedback and bug reports are welcome via [Issues](../../issues).

## Installation

The dependencies are the same as for [PlanTUS](https://github.com/mlueckel/PlanTUS). The toolbox code itself comes from this repository (you don't need to install the original PlanTUS).

1. **Install [SimNIBS](https://simnibs.github.io/simnibs/build/html/installation/simnibs_installer.html) ≥ 4.** PlanTUS runs inside its Python environment, and you need SimNIBS' `charm` to create the head model.
2. **Get this toolbox:**
   ```bash
   git clone https://github.com/nasyneural/PlanTUS-avoidant.git
   cd <repo>
   ```
   (or click **Code - Download ZIP** on this page and unzip it).
3. **Install the extra Python packages** into the SimNIBS environment:
   ```bash
   conda activate simnibs_env      # the name of your SimNIBS environment may differ
   pip install nilearn pyyaml h5py trimesh vtk PyQt5 potpourri3d
   ```
   `potpourri3d` is optional. FSL and ANTs are only needed for `ImageTransform_4kPlan.py` (preparing a T1 for k-Plan).

Connectome Workbench is not needed.

## Usage

Inputs: a T1 with SimNIBS `charm` already run on it, a target mask and an optional avoid mask, all in T1 space. Binary masks and probability maps (0-1 or 0-100) both work.

```bash
python PlanTUS_wrapper.py <T1.nii.gz> <subject.msh> <target.nii.gz> PlanTUS_config_CTX-545.yaml --avoid_roi <avoid.nii.gz>
```

Leave out `--avoid_roi` to plan "any part of the target" placements with no region to avoid.

The viewer opens on the best candidate. Right-click the head to pick another one, look at the images on the right, check the verdict below the volume views, then click **Save Placement**. A placement that breaks a rule is rejected with an explanation, and nothing is saved.

### Command-line options

| Argument / flag | Description |
|---|---|
| `t1`, `mesh`, `roi`, `config` | T1 image, SimNIBS `.msh` mesh, target mask, YAML config (all required) |
| `--avoid_roi <mask>` | Mask of the region the focus should stay out of |
| `--placement_only <N>` | Skip the viewer and save the placement for vertex `N` (exits with an error if it's rejected) |
| `--skip_viewer` | Compute all maps, but don't open the viewer |
| `--babelbrain_integration` | After a placement is accepted, offer to hand it to BabelBrain |
| `--overwrite` / `--reuse_existing` | What to do if results for the same inputs and settings already exist |

## Placement rules

The focus sits on the beam axis, at `focus_depth_fraction` along the longest stretch where the beam crosses the target. A placement is accepted if:

1. the beam crosses the target;
2. the focal distance is within the transducer's range (or clamped, if `clamp_focal_distance: true`);
3. the focus overlaps the target by at least `min_target_overlap_fraction`;
4. the focus overlaps the avoid region by at most `max_avoid_overlap_fraction`;
5. with `avoid_mode: proximal` / `path`, the beam doesn't cross the avoid region before the focus / at all.

The maps and the live verdict use a fast estimate; **Save Placement** checks exactly, so a point right at a limit can occasionally flip.

## Key settings (end of the config file)

| Key | Default | Meaning |
|---|---|---|
| `focus_depth_fraction` | `0.5` | Focus position along the target crossing (0 = near edge, 1 = far edge) |
| `max_avoid_overlap_fraction` | `0.05` | Largest share of the focus allowed in the avoid region (here 5%) |
| `min_target_overlap_fraction` | `0.0` | Share of the focus required in the target (0.3-0.5 for small targets) |
| `avoid_mode` | `focus` | `focus`, `proximal` or `path` |
| `clamp_focal_distance` | `false` | Clamp an out-of-range focal distance instead of rejecting the placement |
| `use_ellipsoid_overlap_check` | `true` | Apply the focus-overlap rules |
| `target_threshold` / `avoid_threshold` | `0.5` / `0.25` | Mask thresholds (stricter target, looser avoid region is safer) |
| `score_weight_intersection` / `_depth` / `_avoid_margin` | `0.5` / `0.2` / `0.3` | Ranking weights: target crossed, shorter depth, distance from the avoid limit |
| `avoid_margin_mm` | `10.0` | Clearance at which the avoid-margin term reaches its maximum |

## Outputs

Results go to `<m2m folder>/PlanTUS/<target name>/`. Each saved placement (`vtx<N>/`) has the usual PlanTUS exports (Localite, k-Plan `.kps`, Brainsight, BabelBrain) plus `PlacementReport.json` with the focus position and its exact overlap with target and avoid region.

## Good to know

- Check the voxel counts printed for each mask on the first run.
- No candidates? Try another `focus_depth_fraction`, `clamp_focal_distance: true`, or a looser `max_avoid_overlap_fraction`.
- A run with a different avoid region uses the same results folder; PlanTUS asks before overwriting.
 
### Differences from original PlanTUS

| | PlanTUS | PlanTUS-avoidant |
|---|---|---|
| Distance and tilt maps | to the target's center of gravity | to the nearest part of the target |
| Default beam orientation | towards the target center | along the skin normal |
| Focus position | normal-ray crossing midpoint (or distance to center) | on the beam axis, at `focus_depth_fraction` along the longest crossing |
| Out-of-range focal distance | clamped | rejected (unless `clamp_focal_distance: true`) |
| Target crossings along the beam | up to two; more gives NaN | all summed |
| Masks | used as given | binarized at `target_threshold` / `avoid_threshold` |
| Checks before saving | none | target and avoid rules; nothing written if rejected |
| Viewer start point | highest composite score | highest candidate score |
| BabelBrain anchor | target center (or a point on the beam) | focus center |

Unchanged:
- head and skull surfaces, the scalp no-go mask, skin-skull angle and skull thickness;
- the composite-score formula (it now receives the nearest-part distance and tilt);
- result caching;
- all export formats.
 
## Roadmap

In progress:

- [ ] **Several avoid regions** (repeat `--avoid_roi`), each with its own threshold and overlap limit
- [ ] **Center-of-gravity targeting with avoidance**, for small, compact targets
- [ ] **One tool for both modes**: original PlanTUS targeting and target/avoid planning, chosen with a flag
- [ ] Separate results folders per mode and avoid-region set

Suggestions? Open an [issue](../../issues).

## Acknowledgements

This project is based on PlanTUS
by [Maximilian Lueckel](https://github.com/mlueckel).

Original repository: https://github.com/mlueckel/PlanTUS

MIT License (see `LICENSE.md`, original copyright © 2025 Maximilian Lueckel).

Original paper:
> Lueckel, M., Vijayakumar, S., & Bergmann, T. O. (2025). PlanTUS: A heuristic tool for prospective planning of transcranial ultrasound transducer placements. *Brain Stimulation, 18*(5), 1563-1565. https://doi.org/10.1016/j.brs.2025.08.013

Modifications and additional functionality
implemented by Ana Grigoreva
