# Mega Frankenstein with extra public pieces

Base graft: FlyWire CX + MICrONS mouse + H01 human.
Added: herm/male/dauer worm, finch Area X, MaleCNS CX, Ciona, Platynereis SM, mouse retina.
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
- `platy`: 79
- `retina`: 1000
- MEGA total: 13926

## Means

| Arm | MC ↑ | NARMA ↓ | PC_HARD ↑ |
|---|---:|---:|---:|
| `FRANKEN_FIXED` | 15.5441±0.5218 | 0.3551±0.0186 | 0.8515±0.0493 |
| `MEGA_FIXED` | 15.2770±0.5967 | 0.3117±0.0233 | 0.9200±0.0231 |
| `ER_MEGA` | 16.8841±0.7691 | 0.3149±0.0235 | 0.9503±0.0145 |

## Paired comparisons

- MEGA vs random twin, MC: mean delta -1.6071, p=1.
- MEGA vs random twin, NARMA: mean delta -0.0032, p=0.1914.
- MEGA vs random twin, PC_HARD: mean delta -0.0303, p=1.
- MEGA vs base Frankenstein, MC: mean delta -0.2670, p=0.9727.
- MEGA vs base Frankenstein, NARMA: mean delta -0.0434, p=0.003906.
- MEGA vs base Frankenstein, PC_HARD: mean delta +0.0684, p=0.003906.

## Catalog notes

- Added from public no-login downloads: herm/male/dauer worm, finch Area X, MaleCNS CX,
  Ciona tadpole CNS, Platynereis sensory–motor, mouse retina IPL.
- Still blocked or unusable: Fish1 (CAVE login), octopus neuron edge list (viewer only),
  Fire&Wire zebrafish draft, full Platynereis body (R tbl_graph only).
