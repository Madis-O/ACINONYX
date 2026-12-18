# ACINONYX

My attempt at the fastest legged quadruped I can get on paper, essentially Mac but on crack. Straight-line sprinter in one burst with no turning, no endurance, cracked up sprinter as I've said. Real parts only and every number has to hold up in MuJoCo before I believe it. Lives next to [M.C.F.D.](https://github.com/Madis-O/M.C.F.D.) (my robot dog project) and uses [HEPHAESTUS](https://github.com/Madis-O/HEPHAESTUS) to generate the legs. Very much a seed right now so bear with me !!!!!!!!!!

The bar to beat is Black Panther 2 (ZJU): 10.74 m/s outdoor at Fr 21.4. I score on Froude number (v² / g·hip height), not raw m/s, because a bigger robot gets faster for free. As you can clearly tell I am very very competitive. 

## What it does

Nothing runs yet lol. The plan, roughly:

- Reproduce BP2 in a 2D sagittal model from its published numbers first, if that fails I stop
- Motor model with the real torque-speed trapezoid (back-EMF is the wall, not peak torque)
- MuJoCo body built from one `acinonyx.toml`, trained through Mac's Isaac Lab pipeline
- Sweep bus voltage and gear ratio -> top speed
- HEPHAESTUS legs sized for hip inertia, loads pulled straight from sim logs

Rigid torso for v1, spine comes later once the basics work.

## Layout

- `ACINONYX.md`: the bible. Benchmarks, sources, the build ladder.
- `model/`, `sim/`, `specs/`: coming as the ladder gets worked.
- `out/`: STLs and logs, gitignored.

<a href="https://nullsec.nl">
  <img src="https://nullsec.nl/88x31.gif?v=1" alt="NullSec" width="88" height="31">
</a>
