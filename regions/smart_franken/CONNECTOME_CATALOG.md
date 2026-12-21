# Public brain connectomes checked for this graft

Date: 2026-12-21. Only pieces with a usable neuron↔neuron edge list and no login were built.

## Biology of each piece

| Animal / piece | What it is biologically | Why it is interesting in a graft |
|---|---|---|
| Fly CX (♀/♂) | Central complex: navigation, heading, and action selection | Compact recurrent “compass” hub |
| Mouse VISp | Primary visual cortex (MICrONS proofread patch) | Layered mammalian cortex with L4 drive / L5 output |
| Human H01 MTG | Temporal cortex EM sample | Sparse human cortical graph |
| C. elegans herm | Adult hermaphrodite whole-animal nervous system | Sensory → command → motor chain in ~300 cells |
| C. elegans male | Adult male; mating rays, HOA/HOB, remodeled shared cells | Sex-specific circuit expansion |
| C. elegans dauer | Stress diapause larva (Yim 2024) | Survival-remodeled amphid / nerve-ring wiring |
| Zebra finch Area X | Song-system basal ganglia homolog | Learning-related loop with HVC/LMAN afferents |
| Ciona tadpole CNS | Ascidian larva; chordate sibling of vertebrates | Left–right brain asymmetry + swim motor chain |
| Platynereis SM | Marine annelid larva visual navigation circuit | Phototaxis onto ciliary/muscle effectors; MB homologs in full body |
| Mouse retina IPL | Bipolar / amacrine / RGC contactome | Peripheral visual transform before cortex |

## Added to MEGA

| Piece | Source | Module size | Notes |
|---|---|---:|---|
| FlyWire CX (female) | Shiu Connectivity_783 + FlyWire annotations | 2,875 | Base graft |
| Mouse VISp cortex | Zenodo MICrONS v1412 proofread subset | 1,871 | Base graft |
| Human H01 cortex | Hugging Face H01 edges | 2,087 | Base graft |
| C. elegans hermaphrodite | Cook 2019 via OpenWorm edgelist | ~300 | Sensory→L4, command→L5 |
| Zebra finch Area X | SyConn j0251 v8 public npy | 2,000 subsample | Locals + HVC/LMAN/DA |
| Male fly CX | Janelia MaleCNS v1.0 flat tables | 2,950 | `class == CX` |
| Ciona tadpole CNS | Ryan 2016 via Netzschleuder | 205 | Chordate sibling |
| C. elegans male | Cook 2019 SI5 via OpenWorm cect | 380 | Mating circuits |
| C. elegans dauer | Yim 2024 via OpenWorm cect | 179 | Diapause remodel |
| Platynereis sensory–motor | Randel 2014 (Lynn mirror) | 79 | Visual navigation |
| Mouse retina IPL | Helmstaedter 2013 (Lynn mirror) | 1,000 top-degree | Contact area weights |

## Looked up, not added

| Dataset | Why not |
|---|---|
| Larval zebrafish Fish1 | Needs a CAVE / Google token. No public flat synapse table. |
| Fish Fire&Wire | Draft vertebrate whole-brain; no no-login edge dump used here. |
| Octopus vertical / optic lobe | Neuroglancer / EM only; no released neuron×neuron edge list. |
| Platynereis whole-body (Verasztó 2025) | Public, but graph is R `tbl_graph` (.rds); sensory–motor CSV used instead. |
| MaleCNS full brain | Public, but ~166k neurons / 1.1 GB; CX cut used instead. |
| Eyewire II retina | Sign-up / onboarding for full EM; Helmstaedter IPL used instead. |
| Macaque Markov FLNe | Area-level tract-tracing (already expanded in `regions/macaque`); not neuron EM. |
| Chatbot / quantum repos | Not connectomes. |

## Rebuild

```bash
python regions/smart_franken/build_worm_module.py
python regions/smart_franken/build_finch_module.py
python regions/smart_franken/build_male_cx_module.py
python regions/smart_franken/build_ciona_module.py
python regions/smart_franken/build_male_worm_module.py
python regions/smart_franken/build_dauer_module.py
python regions/smart_franken/build_platy_module.py
python regions/smart_franken/build_retina_module.py
python regions/smart_franken/mega_extra.py
python regions/smart_franken/analyze_mega_extra.py
```

Raw downloads stay outside git.
