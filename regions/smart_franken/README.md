# Smart Frankenstein

A fly–mouse–human graft built from public connectomes, using the recipe that previously scored best among the real grafts: the three blocks, weak bridges through the fly hub, and fixed delays.

`mega_extra.py` then adds more public pieces: Cook worm (herm + male + dauer), Witvliet L1, zebra finch Area X, MaleCNS CX + mushroom body, FlyWire female mushroom body, Ciona tadpole CNS, Platynereis whole-body larva, and mouse retina IPL. A Fish1 rhombomere-3 module is built and is not yet in the MEGA score. The 3D soma viewer is `brain_view/`.

This is not a claim that the animal wiring is smarter than a matched random network. The runs below are the check. See `CONNECTOME_CATALOG.md` for biology notes and what was looked up online.

## Rebuild the modules

Raw downloads stay out of git.

```bash
python regions/smart_franken/build_fly_cx_module.py --connectivity path/to/Connectivity_783.parquet --annotations path/to/ann.tsv
python regions/hybrid_human/build_human_module.py
python regions/smart_franken/install_human_module.py
python regions/smart_franken/build_mouse_module.py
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
python regions/smart_franken/smart_franken.py
python regions/smart_franken/mega_extra.py
python regions/smart_franken/analyze_smart_franken.py
python regions/smart_franken/analyze_mega_extra.py
```

Human edges come from Hugging Face `NathanRoll/h01-cortex-snn`. Mouse edges come from Zenodo `10.5281/zenodo.16744240`. Fly edges come from the Shiu FlyWire v783 connectivity table plus FlyWire annotations. Extra animal sources and biology notes are in `CONNECTOME_CATALOG.md`.
