# Frankenstein pilots VEX AIR

The MEGA graft flies the same VEX AIR rings course as the fly pilot.

The graft has 34,144 units from the public pieces in `regions/smart_franken/mega_extra.py`, including the fish hindbrain module and the macaque S1 module. Weights and spectral radius 0.9 are the scored graft. The drone step uses leak 0.5 and no delays, so the activity can move within a flight frame. The memory score still uses leak 0.2 and delays 1..5. A linear readout maps that activity onto throttle, yaw, pitch, and roll. The readout is trained to copy a ring-following teacher.

Checked flight: the trained readout passed all 12 rings and landed on two runs, with 9 collisions each time. The teacher also finished the course with 9 collisions. This is a reservoir demo. The drone is not being flown by a living brain. Dolphin MRI is on the brain map only. There is no dolphin synapse list to graft.

## Run

```bash
python -m http.server 8767 --bind 127.0.0.1
```

Open `http://127.0.0.1:8767/` from this folder.

- **Frankenstein** flies with the trained readout.
- **Teacher** is the hand-written ring follower used for training.
- **Human** returns the sticks to the simulator keyboard.

## Rebuild

Local module files stay out of git. The committed `franken.bin` is the exported graft.

```bash
python export_franken.py
python train_pilot.py --mode teacher --dagger --seconds 70
```
