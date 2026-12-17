# Methodology & Mathematical Formulation (`ocs-optics-sim` v2.0)

> **Purpose:** This technical note documents every physical equation, stochastic assumption, and optimization constraint in `ocs-optics-sim` so optical engineers, hyperscaler architects, and automated validators can audit or reproduce every result independently.

---

## 1. Motivation: Closing the Gap Between Networking Papers and Optical Physics

Recent AI networking systems research—including *TopoOpt* (NSDI), *Flux* ([arXiv:2609.25949](https://arxiv.org/abs/2609.25949)), and *Workload-Static OCS* ([arXiv:2611.05104](https://arxiv.org/abs/2611.05104))—demonstrates large scheduling and energy gains from Optical Circuit Switches (OCS) in LLM training and MoE inference. However, those models largely treat the OCS as an **idealized, lossless, fault-free crossbar**.

Conversely, vendor sales spreadsheets model static average dB link budgets but ignore distributed-training checkpoint rollbacks, correlated rack failures, warm-spare blocking, and port-level insertion-loss heterogeneity.

`ocs-optics-sim` bridges both layers in a single reproducible, open-source framework aligned with **Open Compute Project (OCP) OCS Sub-Project** terminology.

---

## 2. Physical Optical Link-Budget Model (`optical_budget.py`)

For an end-to-end scale-out optical path of length $d$ (km) traversing $N_{\text{conn}}$ patch connectors and $H$ transparent OCS hops (with $H = 0$ for an O-E-O Electrical Packet Switch spine):

$$L_{\text{total}} = d \cdot (\alpha_{\text{fiber}} + \alpha_{\text{disp}}) + N_{\text{conn}} \cdot L_{\text{conn}} + H \cdot (\mu_{\text{IL}} + L_{\text{PDL}} + L_{\text{unif}}) + L_{\text{EOL}}$$

where:
- $\alpha_{\text{fiber}}$: fiber attenuation (0.35 dB/km for SMF-28 O-band; 0.18 dB/km for HC-NANF hollow-core fiber),
- $\alpha_{\text{disp}}$: incremental chromatic dispersion / TDECQ penalty per km for the chosen line rate and laser technology,
- $\mu_{\text{IL}}$, $L_{\text{PDL}}$, $L_{\text{unif}}$: OCS mean insertion loss, polarization-dependent loss, and worst-case port uniformity penalty,
- $L_{\text{EOL}}$: end-of-life laser aging & connector degradation margin (default 1.0 dB).

A transceiver tier $t$ with optical power budget $B_t$ and maximum reach $d_{\max,t}$ closes the link iff:
1. $R_t = R_{\text{cluster}}$,
2. Fiber types match (SMF transceivers are also compatible with HC-NANF hollow-core fiber),
3. $d \le d_{\max,t}$, and
4. Residual margin $M_t = B_t - L_{\text{total}} \ge 0$.

Among all feasible tiers, the simulator automatically selects $\arg\min_t \text{Price}_t$, revealing the exact **insertion-loss transition cliffs** where an OCS pushes a link from lower-budget SiPh DR8 to higher-budget InP EML (2xFR4 / LR8) or coherent ZR+.

---

## 3. Vectorized Monte Carlo Fault, Checkpoint & Workload Model (`monte_carlo.py`)

Over a multi-year horizon $T$ (default 3.0 years = 26,280 hours) and $S$ Monte Carlo trials (default $S = 1{,}500$), the engine samples four independent Poisson failure processes:
1. **GPU / HBM / NVLink faults** ($\lambda_{\text{gpu}} = N_{\text{active}} \cdot \text{AFR}_{\text{gpu}} \cdot T$),
2. **Correlated rack / power / ToR faults** ($\lambda_{\text{rack}} = N_{\text{racks,active}} \cdot \text{AFR}_{\text{rack}} \cdot T$),
3. **Transceiver faults** ($\lambda_{\text{tx}} = N_{\text{tx}} \cdot \text{AFR}_{\text{tx}} \cdot T$, where $N_{\text{tx}}$ is $2\times$ larger for O-E-O EPS spines than transparent OCS spines),
4. **Spine switch chassis faults** ($\lambda_{\text{sw}} = N_{\text{sw}} \cdot \text{AFR}_{\text{sw}} \cdot T$, distinguishing solid-state DLC OCS from mechanical 3D-MEMS and electrical ASIC spines).

### Warm-Spare Pool Availability (Erlang-B)
An OCS cluster with warm-spare fraction $f_{\text{spare}}$ reserves $c = \text{round}(N_{\text{racks}} f_{\text{spare}})$ optical spare racks. Under repair load $\rho = \frac{\lambda_{\text{gpu}} + \lambda_{\text{rack}}}{T_{\text{hr}}} \cdot \text{MTTR}_{\text{manual}}$, the probability that a failure finds an available warm spare is computed via exact **Erlang-B** blocking recursion:

$$P_{\text{hit}} = 1 - B(c, \rho), \qquad B(0,\rho)=1, \quad B(k,\rho) = \frac{\rho B(k-1,\rho)}{k + \rho B(k-1,\rho)}$$

- **Spared faults** fail over optically in $\text{MTTR}_{\text{OCS}}$ (~5 min, log-normally distributed).
- **Unspared faults** (all EPS faults, or OCS faults when spares are exhausted) incur physical repair $\text{MTTR}_{\text{manual}}$ plus an elastic re-sharding stall across the active training slice.

### Young-Daly Checkpointing & Exact Loss Conservation
Active synchronous training jobs of effective size $J_{\text{train}}$ checkpoint at the bounded **Young-Daly** optimal interval:

$$\tau^* = \text{clip}\!\left(\sqrt{\frac{2 \, t_{\text{ckpt}}}{\lambda_{\text{job}}}}, \; 0.25\text{ h}, \; 4.0\text{ h}\right)$$

Each training interruption loses $\frac{1}{2}\tau^* + t_{\text{reload}}$ of compute across $J_{\text{train}}$ GPUs (with a $1.25\times$ re-sharding multiplier on unspared interruptions). All nine fractional loss sources sum **exactly** to $1 - \text{Goodput}$ without artificial clipping:

$$\text{Goodput} = 1 - \left(f_{\text{gpu}} + f_{\text{rack}} + f_{\text{tx}} + f_{\text{sw}} + f_{\text{ckpt\_write}} + f_{\text{rollback}} + f_{\text{spare}} + f_{\text{frag}} + f_{\text{reconfig}}\right)$$

---

## 4. Optical-Budget-Constrained MILP Topology Optimizer (`topology_optimizer.py`)

To quantify the **"Lossless-Crossbar Illusion"**, consider $N$ AI compute pods on a datacenter floor with Manhattan fiber distances $D_{uv}$, an AI communication demand matrix $W_{uv}$ (3D-parallelism AllReduce rings + pipeline strides + skewed MoE All-to-All traffic), and heterogeneous OCS port-pair insertion losses $L^{\text{OCS}}_{pq} \sim \mathcal{N}(\mu_{\text{IL}}, \sigma_{\text{IL}}^2)$.

We compare three policies solved via **SciPy HiGHS MILP**:
1. **Naive (Lossless-Crossbar) MILP:** Maximizes $\sum_{u<v} W_{uv} x_{uv}$ subject to port degree $\sum_{v} x_{uv} \le C$ and $x_{uv} \in \{0,\dots,2\}$ with no optical-loss constraints. Violating circuits require hidden transceiver upgrades ($2 \times \text{trunk\_size} \times \Delta\text{Price}$).
2. **Physics-Aware Port-Matched Strict-Closure MILP:** First runs a 2-opt quadratic assignment permutation of pods to OCS port banks minimizing demand-weighted budget excess $\sum_{u<v} W_{uv} \max(0, L_{uv} - B_{\text{base}})$, then enforces $x_{uv} = 0$ on non-closing pairs (**0% optical violations, $0 upgrades**).
3. **Physics-Aware Selective-Upgrade Hybrid MILP:** Jointly optimizes base circuits $x^{\text{base}}_{uv}$ and selectively upgraded circuits $x^{\text{upg}}_{uv}$ with an upgrade penalty, upgrading only the highest-value bottleneck edges while rerouting lower-priority demand over closing paths.

---

## 5. Multi-Generation Rate Transparency & 3-Year TCO (`economics.py`)

Because an OCS is bit-rate and protocol transparent (400G → 800G → 1.6T → 3.2T), upgrading line rates within the cluster's lifecycle requires replacing only leaf/endpoint transceivers—whereas an Electrical Packet Spine requires a forklift swap of both the spine ASIC chassis and $2\times$ spine+leaf transceivers. Total 3-year network TCO sums initial CapEx, upgrade CapEx, and PUE-scaled continuous network electricity OpEx, evaluated alongside the dollar value of Monte Carlo effective GPU goodput.

---

## 6. v2.0 Production JAX Machine Learning Models

### 6.1 Edge-Attributed MPNN Real-Time Optical-Budget OCS Controller (`ml_gnn_controller.py`)
- **Architecture:** 3-layer symmetric Edge-Attributed Message-Passing Neural Network in JAX (`19,748` trainable parameters, serialized in `models/edge_gnn_v2.npz`). Each edge $(u,v)$ carries `[normalized_demand, optical_margin_db, feasibility_flag, distance_norm, degree_pressure]` updated iteratively via node-aggregated neighborhood context.
- **Training & Split:** Trained via imitation learning (weighted BCE against exact SciPy HiGHS MILP ground-truth circuits) on 64 randomized 20-pod optical topologies, evaluated strictly on 20 unseen held-out topologies AND **zero-shot scaled** to 40, 64, and 96 pods (up to 4,560 candidate optical edges).
- **Hard Optical-Closure Projection:** Inference scores pass through a deterministic $O(E \log E)$ capacity- and optical-budget-constrained projection (`project_scores_to_valid_circuits`) mathematically guaranteeing **0 optical violations** at every scale.

### 6.2 Temporal 1D-CNN + Self-Attention DOM Telemetry Hazard Model (`ml_predictive_failover.py`)
- **Architecture:** 2-layer residual Temporal 1D-CNN + scaled dot-product temporal Self-Attention + `[mean, max, last_step]` pooling head (`5,641` parameters, serialized in `models/dom_hazard_v2.npz`).
- **Physics Telemetry & Split:** 2,800 24-hour 5-channel transceiver DOM windows (`laser_bias_ma`, `tx_power_dbm`, `rx_power_dbm`, `case_temp_c`, `log10_pre_fec_ber`) combining gradual wear-out precursors (78% of faults), unpredictable abrupt faults (22%), healthy baselines, and hard-negative benign rack thermal transients (45% of negatives). Strict 80/20 split with channel standardization fit **exclusively on training data**.
- **Coupled 32,768-GPU Economic Evaluation:** Held-out test Recall and False-Positive Rate are coupled directly into the 3-year cluster model: caught precursors drain cleanly at the next checkpoint barrier (zero rollback loss), while false alarms pay both a 35 s synchronous cluster-wide quiesce/NCCL-rebuild barrier and a non-linear warm-spare exhaustion penalty when daily false swaps exceed the provisioned warm-spare buffer.
