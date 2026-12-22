# Mega Frankenstein with extra public pieces

Base graft: FlyWire CX + MICrONS mouse + H01 human.
Added: herm/male/dauer/L1 worm, finch Area X, MaleCNS CX+MB, FlyWire female MB, Ciona, Platynereis full, mouse retina, Fish1 rhombomere 3, macaque S1.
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
- `fly_mb`: 6289
- `fish`: 4503
- `macaque`: 3200
- MEGA total: 34144

## Means

| Arm | MC ↑ | NARMA ↓ | PC_HARD ↑ |
|---|---:|---:|---:|
| `FRANKEN_FIXED` | 15.5440±0.5217 | 0.3551±0.0186 | 0.8515±0.0493 |
| `MEGA_FIXED` | 15.8169±0.8865 | 0.2879±0.0127 | 0.9273±0.0274 |
| `ER_MEGA` | 10.7974±4.3094 | 1.2537±1.4602 | 0.9046±0.0368 |

## Paired comparisons

- MEGA vs random twin, MC: mean delta +5.0195, p=0.01953.
- MEGA vs random twin, NARMA: mean delta -0.9658, p=0.003906.
- MEGA vs random twin, PC_HARD: mean delta +0.0227, p=0.02734.
- MEGA vs base Frankenstein, MC: mean delta +0.2728, p=0.05469.
- MEGA vs base Frankenstein, NARMA: mean delta -0.0672, p=0.003906.
- MEGA vs base Frankenstein, PC_HARD: mean delta +0.0758, p=0.003906.

The random twin was unstable on this run. ER MC seeds ranged from 5.715 to 18.692, and 3 ER NARMA seeds were above 1. MEGA itself stayed in a tight band. This is still a reservoir check, not a claim that the animal wiring is a brain.

## Catalog notes

- Added from public downloads: herm/male/dauer/L1 worm, finch Area X, MaleCNS CX+MB,
  FlyWire female MB (KC/MBON/DAN/ALPN), Ciona tadpole CNS, Platynereis whole-body, mouse retina IPL,
  Fish1 rhombomere 3, and the Loomba macaque L2/3 S1 patch.
- FlyWire CAVE login confirmed `flywire_fafb_public` v783; wiring still from the public Shiu dump.
- Dolphin MRI is on the live map only. No dolphin synapse list was found.
- The same MEGA graft is exported for the VEX AIR drone course in `demos/franken-pilot/`.
- MICrONS CAVE (`minnie65_public`) still needs its terms of service accepted.
- Still unusable: octopus (viewer only), Fire&Wire (restricted).
