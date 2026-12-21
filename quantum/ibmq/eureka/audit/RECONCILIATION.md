# QDR reconciliation

**Time:** 2026-11-03T13:28:13.888294-05:00  
**Fingerprint:** `0540ec59b35d3dfd`

## Cause of 76 vs 80.5 and -0.053 vs -9.15 kHz

Same raw IBM counts. Different classical fits:

| | Joint XY (canonical) | X-only (legacy) |
| --- | ---: | ---: |
| T2* (us) | **80.4973** | **75.6418** |
| omega (rad/us) | -0.0048807 | 5.2764992753990805e-08 |

ZZ: canonical eta = **-0.057460 rad/us = -9.145 kHz**.

Echo T2 = **84.44 us**. Cal T2 ~ **135.9 us**.

Drift alpha = -1.83567e-05 (BIC joint=14985.7, drift=14995.1).
