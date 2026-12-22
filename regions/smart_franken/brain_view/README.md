# Brain point-cloud viewer

Interactive 3D view of public soma positions.

- Fly: FlyWire v783 somas, colored by area. Playback brightness is a display simulation on the real wiring. Sensory cells get a pulse. Gain is raised so the spread is visible. This is not a live recording, and it is not the scored reservoir scale.
- Fish: Fish1 soma positions colored by the MECE atlas. Only rhombomere 3 cells carry a simulated trace.
- Macaque: Loomba L2/3 S1 agglomerates placed at their mean synapse position. Brightness is a display simulation on that local wiring.
- Dolphin: Brain Catalogue MRI samples. Colors are intensity bands. There is no synapse list, so this cloud stays still.

Rebuild, from the repo root, after the local tables are in place:

```bash
python regions/smart_franken/brain_view/build_view.py
python -m http.server 8766 --bind 127.0.0.1 --directory regions/smart_franken/brain_view
```

Open http://127.0.0.1:8766/
