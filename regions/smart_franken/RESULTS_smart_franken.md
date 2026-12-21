# Smart Frankenstein results

FlyWire CX + MICrONS mouse + H01 human, fixed delays 1..5, leak 0.2, bridge sigma 0.05.
Ridge alpha tuned per arm and task on seeds 90-92. Eval seeds 0-7.
ER_FIXED is the same size, density, signs, delays, and bridge recipe with random block wiring.

This is a reservoir score, not animal behavior. Earlier runs in this repo already found that
matched random wiring often beats the real graft on these generic tasks.

## Means

| Arm | MC ↑ | NARMA ↓ | PC_HARD ↑ |
|---|---:|---:|---:|
| `FLY_CX_FIXED` | 17.5804±0.8882 | 0.4343±0.0265 | 0.8369±0.0524 |
| `FRANKEN_FIXED` | 15.5441±0.5217 | 0.3551±0.0186 | 0.8515±0.0493 |
| `ER_FIXED` | 16.9683±0.8249 | 0.2846±0.0237 | 0.9224±0.0315 |

## Paired comparisons, seeds 0-7

One-sided Wilcoxon. With n=8, p=0.0039 means every seed went the same way.

- FRANKEN vs random twin, MC: mean delta -1.4242, p=1.
- FRANKEN vs random twin, NARMA: mean delta +0.0705, p=0.9961.
- FRANKEN vs random twin, PC_HARD: mean delta -0.0709, p=1.
- FRANKEN vs fly CX, MC: mean delta -2.0363, p=1.
- FRANKEN vs fly CX, NARMA: mean delta -0.0792, p=0.003906.
- FRANKEN vs fly CX, PC_HARD: mean delta +0.0147, p=0.003906.

## Tuned alpha

- `FLY_CX_FIXED:MC`: 1e-08
- `FLY_CX_FIXED:NARMA`: 1e-08
- `FLY_CX_FIXED:PC_HARD`: 0.01
- `FRANKEN_FIXED:MC`: 1e-08
- `FRANKEN_FIXED:NARMA`: 1e-08
- `FRANKEN_FIXED:PC_HARD`: 0.1
- `ER_FIXED:MC`: 0.0001
- `ER_FIXED:NARMA`: 1e-08
- `ER_FIXED:PC_HARD`: 1.0

## What was left out

- Chatbot / quantum repos: those projects are classical simulations and do not add a connectome.
- Fish1, octopus, and male CNS: no usable public edge list was loaded for this graft.
- Real myelin delays: extractor is absent here, and the earlier graft did not inherit the human-patch myelin win.
- C. elegans and zebra finch: mega-Frankenstein already found that adding them did not beat size-matched controls.
