# Third-party notices

The MIT license in `LICENSE` covers the code in this repository. The following bundled assets and
dependencies keep their own licenses:

| Component | Where | License |
|---|---|---|
| SO-ARM100 / SO-101 CAD meshes, URDF and MJCF, © TheRobotStudio | `blender/so101/`, `public/so101/` | Apache-2.0 (see `blender/so101/LICENSE`), from https://github.com/TheRobotStudio/SO-ARM100 |
| HDRIs and wood/plaster textures, Poly Haven | `public/hdri/`, `public/textures/` | CC0 1.0 |
| MuJoCo (installed by `setup.sh`, not bundled) | `blender/pylibs/` | Apache-2.0 |
| Open Image Denoise weights (web viewer) | `public/weights/` | Apache-2.0 |
| three.js, three-gpu-pathtracer, lil-gui (web viewer, via npm) | `package.json` | MIT |

Changes to the SO-101 model: the finger collision hulls are split into slabs, rubber finger pads, a
retractable suction tool and the scene objects are added at load time by `blender/sim_core.py`. The
original MJCF file is unmodified.
