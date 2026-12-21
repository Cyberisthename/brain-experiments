# Public brain connectomes checked for this graft

Date: 2026-12-21. Only pieces with a usable neuron↔neuron edge list and no login were built.

## Added to MEGA

| Piece | Source | Module size | Notes |
|---|---|---:|---|
| FlyWire CX (female) | Shiu Connectivity_783 + FlyWire annotations | 2,875 | Already in the base graft |
| Mouse VISp cortex | Zenodo MICrONS v1412 proofread subset | 1,871 | Already in the base graft |
| Human H01 cortex | Hugging Face H01 edges | 2,087 | Already in the base graft |
| C. elegans hermaphrodite | Cook 2019 via OpenWorm edgelist | 300 | Sensory→L4, command→L5 proxy layers |
| Zebra finch Area X | SyConn j0251 v8 public npy | 2,000 subsample | Locals + HVC/LMAN/DA afferents |
| Male fly CX | Janelia MaleCNS v1.0 flat tables | 2,950 | `class == CX`; GABA-signed |

## Looked up, not added

| Dataset | Why not |
|---|---|
| Larval zebrafish Fish1 | Needs a CAVE / Google token. No public flat synapse table. |
| Fish Fire&Wire | Draft vertebrate whole-brain connectome; no no-login edge dump used here. |
| Octopus vertical lobe | Neuroglancer / EM only. Paper describes synapses; no released neuron×neuron edge list. |
| Octopus optic lobe | Still no public neuron edge dump. |
| MaleCNS full brain | Public, but 1.1 GB full graph / 166k neurons is too large for this graft; CX cut used instead. |
| Chatbot / quantum repos | Not connectomes. |

## Rebuild

```bash
python regions/smart_franken/build_worm_module.py
python regions/smart_franken/build_finch_module.py
python regions/smart_franken/build_male_cx_module.py
python regions/smart_franken/mega_extra.py
python regions/smart_franken/analyze_mega_extra.py
```

Raw downloads stay outside git.
