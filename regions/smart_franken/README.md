# Smart Frankenstein

A fly–mouse–human graft built from public connectomes, using the recipe that previously scored best among the real grafts: the three blocks, weak bridges through the fly hub, and fixed delays.

This is not a claim that the animal wiring is smarter than a matched random network. The run below is the check.

## Rebuild the modules

Raw downloads stay out of git.

```bash
python regions/smart_franken/build_fly_cx_module.py --connectivity path/to/Connectivity_783.parquet --annotations path/to/ann.tsv
python regions/hybrid_human/build_human_module.py
python regions/smart_franken/install_human_module.py
python regions/smart_franken/build_mouse_module.py
python regions/smart_franken/smart_franken.py
python regions/smart_franken/analyze_smart_franken.py
```

Human edges come from Hugging Face `NathanRoll/h01-cortex-snn`. Mouse edges come from Zenodo `10.5281/zenodo.16744240`. Fly edges come from the Shiu FlyWire v783 connectivity table plus FlyWire annotations.
