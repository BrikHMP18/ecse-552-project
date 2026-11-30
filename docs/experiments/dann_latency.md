# DANN (c) policies: R6 latency

29 November 2026, Brik. Inference time per policy call (R6: under 100 ms) of the seed-0 DANN
policies, read from the test results of [dann.md](dann.md) ("Policies (c), seed 0"). The tests
ran locally on an NVIDIA GeForce RTX 5060 Laptop GPU, not on Modal; the results files are in
`outputs/act_dann_{A,D,E}/n300/seed0/test_{target,source}/results.json` (`latency_ms`), not on
the Hub.

| Policy | Tested on | Success | Latency p95 (ms) | Mean (ms) | Max (ms) | Checkpoint epoch |
|---|---|---:|---:|---:|---:|---:|
| `act_dann_A` | A | 6% | 24.7 | 15.2 | 100.4 | 1833 |
| `act_dann_A` | source | 94% | 10.4 | 10.0 | 12.3 | 1833 |
| `act_dann_D` | D | 0% | 11.0 | 10.2 | 22.9 | 1999 |
| `act_dann_D` | source | 84% | 10.6 | 10.1 | 15.7 | 1999 |
| `act_dann_E` | E | 0% | 10.5 | 10.1 | 23.2 | 1487 |
| `act_dann_E` | source | 63% | 10.3 | 10.0 | 14.3 | 1487 |

100 test rollouts each (seeds 1,000,000+). R6 holds for every run: the highest p95 is 24.7 ms.
