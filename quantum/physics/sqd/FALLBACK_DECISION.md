# System decision (recorded before any QPU job was built or submitted)
Time: 2026-11-12 09:36 EST (14:36 UTC); re-written 09:52 EST after the box reboot wiped the first copy.
Decision: **FALLBACK to N2 6-31G R=1.6 Å, CAS(10e,12o), 24 qubits.**
Reason: the [Co4O4(OH)4(H2O)8]2+ triplet ROHF setup failed.
- Attempt 1 (density fitting, 23 cycles, earlier today): oscillating ±5 mHa, |g|≈0.05, not converged.
- Attempt 2 (integral-direct, low memory so the box keeps >1.5 GB free, neutral-RHF density guess, damping): ~3+ min per SCF cycle
  on the shared box, only 1 cycle completed in ~20 min (E=-6731.636, |g|=1.7); projected 2+ h with no convergence guarantee. Stopped.
No QPU data existed at the time of this decision (IBM job list checked read-only at 09:47 EST: newest job is 2026-11-06).
The neutral-Co4O4 finding (closed shell, lowest triplet +6.9 eV in CAS(12,12)) stands as reported in PLAN.md.
