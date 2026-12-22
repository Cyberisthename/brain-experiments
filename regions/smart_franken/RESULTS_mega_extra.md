# Mega Frankenstein with extra public pieces

Base graft: FlyWire CX + MICrONS mouse + H01 human.
Added: herm/male/dauer/L1 worm, finch Area X, MaleCNS CX+MB, FlyWire female MB, Ciona, Platynereis full, mouse retina.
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
- MEGA total: 26441

## Means

| Arm | MC ↑ | NARMA ↓ | PC_HARD ↑ |
|---|---:|---:|---:|
| `FRANKEN_FIXED` | 15.5440±0.5217 | 0.3551±0.0186 | 0.8515±0.0493 |
| `MEGA_FIXED` | 15.9591±0.7472 | 0.3023±0.0181 | 0.9323±0.0162 |
| `ER_MEGA` | 16.9839±0.9748 | 0.3074±0.0189 | 0.9388±0.0236 |

## Paired comparisons

- MEGA vs random twin, MC: mean delta -1.0248, p=1.
- MEGA vs random twin, NARMA: mean delta -0.0051, p=0.3203.
- MEGA vs random twin, PC_HARD: mean delta -0.0065, p=0.9023.
- MEGA vs base Frankenstein, MC: mean delta +0.4151, p=0.007812.
- MEGA vs base Frankenstein, NARMA: mean delta -0.0528, p=0.003906.
- MEGA vs base Frankenstein, PC_HARD: mean delta +0.0807, p=0.003906.

## Catalog notes

- Added from public downloads: herm/male/dauer/L1 worm, finch Area X, MaleCNS CX+MB,
  FlyWire female MB (KC/MBON/DAN/ALPN), Ciona tadpole CNS, Platynereis whole-body, mouse retina IPL.
- FlyWire CAVE login confirmed `flywire_fafb_public` v783; wiring still from the public Shiu dump.
- Fish1 rhombomere-3 module is built from the public dump and is not yet in this MEGA score.
- MICrONS CAVE (`minnie65_public`) still needs its terms of service accepted.
- Still unusable: octopus (viewer only), Fire&Wire (restricted).
