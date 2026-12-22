# Mega Frankenstein with extra public pieces

Base graft: FlyWire CX + MICrONS mouse + H01 human.
Added: herm/male/dauer/L1 worm, finch Area X, MaleCNS CX+MB, Ciona, Platynereis full, mouse retina.
Fixed delays 1..5. Ridge alpha tuned per arm/task on seeds 90-92. Eval seeds 0-7.

## Module sizes

- `mouse`: 1871
- `human`: 2087
- `fly_cx`: 2875
- `worm`: 300
- `finch`: 2000
- `male_cx`: 2950
- `ciona`: 205
- `male_worm`: 380
- `dauer`: 179
- `platy`: 1639
- `retina`: 1000
- `wit_l1`: 165
- `male_mb`: 4501
- MEGA total: 20152

## Means

| Arm | MC ↑ | NARMA ↓ | PC_HARD ↑ |
|---|---:|---:|---:|
| `FRANKEN_FIXED` | 15.5441±0.5217 | 0.3551±0.0186 | 0.8515±0.0493 |
| `MEGA_FIXED` | 15.3356±0.6422 | 0.3145±0.0287 | 0.9204±0.0603 |
| `ER_MEGA` | 16.9963±1.0585 | 0.3088±0.0167 | 0.9533±0.0143 |

## Paired comparisons

- MEGA vs random twin, MC: mean delta -1.6607, p=1.
- MEGA vs random twin, NARMA: mean delta +0.0056, p=0.6289.
- MEGA vs random twin, PC_HARD: mean delta -0.0329, p=0.9961.
- MEGA vs base Frankenstein, MC: mean delta -0.2085, p=0.9258.
- MEGA vs base Frankenstein, NARMA: mean delta -0.0407, p=0.007812.
- MEGA vs base Frankenstein, PC_HARD: mean delta +0.0689, p=0.003906.

## Catalog notes

- Added from public downloads: herm/male/dauer/L1 worm, finch Area X, MaleCNS CX+MB,
  Ciona tadpole CNS, Platynereis whole-body, mouse retina IPL.
- Still blocked without CAVE_TOKEN: Fish1 zebrafish, FlyWire materialization API.
- Still unusable: octopus (viewer only), Fire&Wire (restricted).
