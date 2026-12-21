# Fly brain pilots VEX AIR

A live demo: the FlyWire central-complex reservoir from `flybrain_reservoir.py` flies the VEX AIR rings course.

The circuit is 2,875 neurons and 300,234 signed synapses, scaled to spectral radius 0.95 with leak 0.5. A linear readout maps that activity onto throttle, yaw, pitch, and roll. The readout was trained to copy a ring-following teacher, then retrained on states the fly brain itself visited.

This is a reservoir demo. The December 2026 compass runs did not produce a working heading bump in this scaled model, so the drone is not being steered by a fly compass.

## Run

```bash
python -m http.server 8765 --bind 127.0.0.1
```

Open `http://127.0.0.1:8765/` from this folder.

- **Fly brain** flies the course.
- **Teacher** is the hand-written ring follower used for training.
- **Human** returns the sticks to the simulator keyboard.
- Shove, wind, sensory noise, silence half the units, and lesion the EPG compass cells while it flies.

## Rebuild

Connectome downloads stay out of git. With local copies of Shiu `Connectivity_783.parquet` and FlyWire annotations:

```bash
python export_cx.py --connectivity path/to/Connectivity_783.parquet --annotations path/to/ann.tsv
python train_pilot.py --mode teacher --dagger --seconds 90
```
