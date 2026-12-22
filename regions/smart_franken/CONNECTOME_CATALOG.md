# Public brain connectomes checked for this graft

Date: 2026-12-22. Only pieces with a usable neuron↔neuron edge list were built. FlyWire and Fish1 access are confirmed. The 3D viewer is `brain_view/`.

## Biology of each piece

| Animal / piece | What it is biologically | Why it is interesting in a graft |
|---|---|---|
| Fly CX (♀/♂) | Central complex: navigation, heading, action selection | Compact recurrent “compass” hub |
| Fly MB (♂) | Mushroom body: sparse KC coding, MBON readout, DAN modulation | Associative learning / olfactory memory |
| Fly MB (♀) | FlyWire Kenyon cells, MBONs, DANs, olfactory projection neurons | Same learning circuit from the female public brain |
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
| Female fly MB | FlyWire v783 KC/MBON/DAN/ALPN | 6,289 | CAVE login confirmed stack; wiring from public dump |
| Fish1 rhombomere 3 | Fish1 frozen dump plus atlas and polarity labels | 4,503 | Sparse labeled hindbrain cut |
| Macaque S1 | Loomba 2022 L2/3 S1 WebKnossos connectome | 3,200 | High-degree agglomerates; synapse-type sign proxy |

## Login-walled

| Dataset | Server | Status |
|---|---|---|
| FlyWire public materialization | `global.daf-apis.com` / `flywire_fafb_public` | Unlocked. Female MB cut added from the public v783 tables. |
| Fish1 larval zebrafish | `global.brain-wire-test.org` / datastack `fish1_full` | Unlocked. Rhombomere-3 module built from the public frozen dump plus atlas and polarity labels, and added to the MEGA graft. |
| MICrONS CAVE | `minnie65_public` | Account must accept the microns_public terms first. Local Zenodo mouse patch already grafted. |
| Eyewire II | signup wall | Not used; Helmstaedter IPL already grafted |

Fish1 token page: https://global.brain-wire-test.org/sticky_auth/settings/tokens. Do not commit tokens.

## Still blocked / skipped

| Dataset | Why |
|---|---|
| Octopus vertical / optic lobe | No neuron×neuron edge dump |
| Fire&Wire zebrafish | Restricted; no public edges |
| MaleCNS full brain | Too large (~166k); CX + MB cuts used |
| Platynereis R tbl_graph only | CSV adjacency used instead |
| Macaque Markov FLNe | Area-level tract tracing, already scored in `regions/macaque/`. The expanded neuron graph lost to its random twin, so it is not in MEGA. |
| Macaque Loomba L2/3 S1 | Public WebKnossos synapse connectome. High-degree agglomerate module, N=3200, added to the MEGA graft. Sign is a spine-head vs shaft/soma proxy. |
| Macaque Loomba L2/3 STG | Synapse table downloaded from the same public query route. The grafted macaque piece is the S1 module. |
| Dolphin | Brain Catalogue bottlenose MRI is on the live map as anatomy. Colors are MRI intensity bands, not a named atlas. No neuron-to-neuron synapse list was found, so nothing was grafted. |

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
python regions/smart_franken/build_fly_mb_module.py --connectivity path/to/Connectivity_783.parquet --annotations path/to/ann.tsv
python regions/smart_franken/mega_extra.py
python regions/smart_franken/analyze_mega_extra.py
```

Raw downloads stay outside git.
