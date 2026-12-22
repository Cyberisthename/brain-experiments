# Public brain connectomes checked for this graft

Date: 2026-12-21. Only pieces with a usable neuron↔neuron edge list were built. CAVE / Google-login datasets need a `CAVE_TOKEN` (see below).

## Biology of each piece

| Animal / piece | What it is biologically | Why it is interesting in a graft |
|---|---|---|
| Fly CX (♀/♂) | Central complex: navigation, heading, action selection | Compact recurrent “compass” hub |
| Fly MB (♂) | Mushroom body: sparse KC coding, MBON readout, DAN modulation | Associative learning / olfactory memory |
| Mouse VISp | Primary visual cortex (MICrONS proofread patch) | Layered mammalian cortex |
| Human H01 MTG | Temporal cortex EM sample | Sparse human cortical graph |
| C. elegans herm | Adult hermaphrodite whole-animal | Sensory → command → motor in ~300 cells |
| C. elegans male | Adult male; mating rays, HOA/HOB | Sex-specific circuit expansion |
| C. elegans dauer | Stress diapause larva (Yim 2024) | Survival-remodeled amphid / nerve ring |
| C. elegans L1 | Witvliet first-larval stage | Developmental wiring before adult synapse load |
| Zebra finch Area X | Song-system basal ganglia homolog | Learning-related loop with HVC/LMAN |
| Ciona tadpole CNS | Ascidian larva; chordate sibling | Left–right asymmetry + swim motor chain |
| Platynereis whole body | Marine annelid larva; MB homologs | Segmented body-wide sensory–motor map |
| Mouse retina IPL | Bipolar / amacrine / RGC contactome | Peripheral visual transform |

## Added to MEGA

| Piece | Source | Module size | Notes |
|---|---|---:|---|
| FlyWire CX (female) | Shiu Connectivity_783 + FlyWire annotations | 2,875 | Base |
| Mouse VISp | Zenodo MICrONS proofread subset | 1,871 | Base |
| Human H01 | Hugging Face H01 edges | 2,087 | Base |
| Worm herm | Cook 2019 OpenWorm edgelist | ~300 | |
| Finch Area X | SyConn j0251 subsample | 2,000 | |
| Male fly CX | MaleCNS `class==CX` | ~2,950 | |
| Ciona | Ryan 2016 Netzschleuder | 205 | |
| Worm male | Cook 2019 SI5 via cect | 380 | |
| Worm dauer | Yim 2024 via cect | 179 | |
| Platynereis full | Verasztó 2025 GitHub adjacency | 1,639 | Replaces smaller SM cut |
| Mouse retina | Helmstaedter 2013 (Lynn mirror) | 1,000 | Top-degree subsample |
| Worm L1 | Witvliet 2021 worm1 | 165 | |
| Male fly MB | MaleCNS KC/MBON/DAN | 4,501 | |

## Login-walled (need `CAVE_TOKEN`)

Google account `lanneryen@gmail.com` hits a **password** prompt for CAVE. Email alone is not enough.

| Dataset | Server | Status |
|---|---|---|
| Fish1 larval zebrafish | `global.brain-wire-test.org` / datastack `fish1_full` | Needs CAVE token after Google login |
| FlyWire public materialization | `global.daf-apis.com` / `flywire_fafb_public` | Same Google CAVE account |
| Eyewire II | signup wall | Not used; Helmstaedter IPL already grafted |

**How to unlock Fish1 / FlyWire tables:** create a token at https://global.brain-wire-test.org/sticky_auth/settings/tokens (or https://global.daf-apis.com/auth/api/v1/create_token), then add it as personal secret `CAVE_TOKEN` at https://cursor.com/dashboard/apps/security/secrets.

## Still blocked / skipped

| Dataset | Why |
|---|---|
| Octopus vertical / optic lobe | No neuron×neuron edge dump |
| Fire&Wire zebrafish | Restricted; no public edges |
| MaleCNS full brain | Too large (~166k); CX + MB cuts used |
| Platynereis R tbl_graph only | CSV adjacency used instead |

## Rebuild

```bash
python regions/smart_franken/build_worm_module.py
python regions/smart_franken/build_finch_module.py
python regions/smart_franken/build_male_cx_module.py
python regions/smart_franken/build_ciona_module.py
python regions/smart_franken/build_male_worm_module.py
python regions/smart_franken/build_dauer_module.py
python regions/smart_franken/build_platy_full_module.py
python regions/smart_franken/build_retina_module.py
python regions/smart_franken/build_witvliet_l1_module.py
python regions/smart_franken/build_male_mb_module.py
python regions/smart_franken/mega_extra.py
python regions/smart_franken/analyze_mega_extra.py
```

Raw downloads stay outside git.
