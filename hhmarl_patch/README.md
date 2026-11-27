# Our changes to the authors' HHMARL code

The authors' public code, [IDSIA-papers/HHMARL_AirCombat](https://github.com/IDSIA-papers/HHMARL_AirCombat), has no
license file, so this repository does not contain it. `hhmarl_b300fab_repro.patch` holds our changes against upstream
commit `b300fab22ca6b30312c5e59029841434ae9dec04`, the commit we reproduced: the paper configurations (`env/configs/*paper*`,
`hier_spec.yaml`, `flat_*.yaml`), `env/env_spec.py`, the reproduction pipeline (`repro/`), smaller changes to the
environment and learner, and our earlier patch files (`*.patch`).

```bash
bash hhmarl_patch/setup_hhmarl.sh     # creates HHMARL_AirCombat/ next to sim2sim_jax/
```

The script downloads that commit from GitHub and applies the patch with `patch -p1`. Comments in the patch that cite the
first author's answers (e-mail of 6 October 2026) refer to technical settings: decision period, episode length, spawn
geometry, cannon cone, batch units and the action space.
