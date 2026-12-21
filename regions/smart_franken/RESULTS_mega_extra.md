# Mega Frankenstein with extra public pieces

Base graft: FlyWire CX + MICrONS mouse + H01 human.
Added: Cook hermaphrodite worm, zebra finch Area X (j0251 subsample), MaleCNS CX.
Fixed delays 1..5. Ridge alpha tuned per arm/task on seeds 90-92. Eval seeds 0-7.

## Module sizes

- `mouse`: 1871
- `human`: 2087
- `fly_cx`: 2875
- `worm`: 300
- `finch`: 2000
- `male_cx`: 2950
- MEGA total: 12083

## Means

| Arm | MC ↑ | NARMA ↓ | PC_HARD ↑ |
|---|---:|---:|---:|
| `FRANKEN_FIXED` | 15.5441±0.5217 | 0.3551±0.0186 | 0.8515±0.0493 |
| `MEGA_FIXED` | 15.7209±0.7259 | 0.3160±0.0187 | 0.8941±0.0626 |
| `ER_MEGA` | 15.8371±0.7515 | 0.3061±0.0152 | 0.9386±0.0238 |

## Paired comparisons

- MEGA vs random twin, MC: mean delta -0.1162, p=0.8086.
- MEGA vs random twin, NARMA: mean delta +0.0099, p=0.9023.
- MEGA vs random twin, PC_HARD: mean delta -0.0445, p=1.
- MEGA vs base Frankenstein, MC: mean delta +0.1768, p=0.1562.
- MEGA vs base Frankenstein, NARMA: mean delta -0.0391, p=0.003906.
- MEGA vs base Frankenstein, PC_HARD: mean delta +0.0426, p=0.007812.

## Catalog notes

- Added from public no-login downloads: worm, finch Area X, MaleCNS CX.
- Still blocked or unusable: Fish1 (CAVE login), octopus neuron edge list (viewer only),
  Fire&Wire zebrafish draft (no flat public edges used here).
