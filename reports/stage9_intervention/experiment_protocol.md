# Stage 9 — Controlled Experiment Protocol

- Allowlisted interventions: `replica_scaling` (`1->2`), `cpu_limit_adjustment` (`0.25->0.75`), `memory_limit_adjustment` (`128M->256M`), `no_action_control`.
- Design: `2` paired randomized treatment/control trials per intervention type (`12` controlled runs total), `8s` pre-intervention + `8s` post-intervention per run, environment reset & verified between every run.
- Traffic shifting omitted (unsupported by single-backend testbed).
