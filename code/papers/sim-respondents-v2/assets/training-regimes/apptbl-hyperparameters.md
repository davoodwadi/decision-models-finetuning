| Setting                                       | Value                                                                                           |
|:----------------------------------------------|:------------------------------------------------------------------------------------------------|
| Base decision models                          | KEV-0.8B (`bf75a6a`), KEV-4B (`6cfce5c`), KEV-9B (`db029f0`)                                    |
| Weights precision                             | bfloat16                                                                                        |
| Decision-head dimension                       | 256                                                                                             |
| LoRA rank $r$                                 | 128                                                                                             |
| LoRA scaling $\alpha_{\mathrm{LoRA}}$         | 128 (scale $\alpha_{\mathrm{LoRA}} / r = 1$)                                                    |
| LoRA initialization                           | Shipped KEV rank-16 adapter copied into first 16 directions; remaining 112 zero-initialized     |
| LoRA dropout                                  | 0.05                                                                                            |
| LoRA target modules                           | All attention, MLP, and Gated DeltaNet linear projections                                       |
| Optimizer                                     | AdamW ($\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$)                                |
| Peak learning rate                            | $5 \times 10^{-5}$                                                                              |
| Learning-rate schedule                        | OneCycle: 10% warmup, cosine annealing, start = peak / 25, end = start / $10^{4}$               |
| Weight decay                                  | 0.01                                                                                            |
| Gradient-norm clipping                        | 1.0                                                                                             |
| Epochs                                        | 3                                                                                               |
| Mini-batch size $\lvert S \rvert$             | 40 tasks from a single training dataset                                                         |
| Random seed                                   | 42                                                                                              |
| Validation cadence                            | Every 128 steps (plus step 0 and final step) on `Flights` and `EV adoption`                     |
| Checkpoint selection                          | Lowest equal-weight average $\mathrm{nCE}$ across `Flights` and `EV adoption`                   |
| Steps, Electricity                            | 465 per epoch (1,395 total)                                                                     |
| Selected step, Electricity                    | 512 / 1,395 / 1,395                                                                             |
| Steps, Drones                                 | 910 per epoch (2,730 total)                                                                     |
| Selected step, Drones                         | 1,408 / 1,408 / 1,408                                                                           |
| Steps, Drones + Electricity                   | 1,375 per epoch (4,125 total)                                                                   |
| Selected step, Drones + Electricity           | 512 / 3,584 / 3,584                                                                             |
