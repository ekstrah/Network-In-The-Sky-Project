# The ns-3 simulation: what one run does

The paper assumes perfect communication: every drone's report reaches the leader at once (assumption A5).
The ns-3 scenario [`ns3/swarmnet/swarmnet.cc`](ns3/swarmnet/swarmnet.cc) checks that assumption. It keeps the
paper's swarm and sends the reports over a simulated Wi-Fi channel. Section 2 of `notebook.ipynb` runs it and
plots the results. This file explains one run step by step.

## What is simulated

| Part | Setting |
|---|---|
| Drones | n drones that do not move, at random points in a 100 m cube. Same positions as the Python simulations for the same seed. |
| Radio | Wi-Fi 802.11a (5 GHz), ad hoc mode, one fixed rate of 6 Mbit/s, 16 dBm transmit power |
| Signal loss | log-distance path loss, exponent 2 (free space). Range is about 365 m, so in the 100 m cube every drone hears every other drone. |
| Network | single hop, UDP over IPv4. Drones know each other's MAC address from the start (no ARP). |
| Traffic | every 200 ms (one SwarmRaft step), every drone except the leader sends one report to the leader, all at the same moment |
| Report size | the size of a real report from `sim/swarm_app.py`: positions plus one range per drone (233 bytes at n = 17) |
| Deadline | the leader decides 50 ms after the step starts. A report that arrives later is not *in time*. |
| Leader | an input (`--leader`). ns-3 never chooses one. The notebook tries every drone as leader. |

Only the reports are on the air. Raft's heartbeats and the leader's decision are not simulated yet.

## One run, step by step

1. **Place the drones.** The positions come from `--pos`. The notebook takes them from `sim/`, so ns-3 and the
   Python simulations use the same swarm.
2. **Start a step.** At the start of each step, every drone except the leader hands one UDP packet to its
   Wi-Fi card. The packet holds the step number and the send time.
3. **Share the channel.** Only one drone can send at a time. Wi-Fi (CSMA/CA) makes every drone listen first
   and wait a random back-off time, so the reports go out one after another. Each report takes about half a
   millisecond on the air, including the leader's acknowledgement.
4. **Receive at the leader.** For each report, the leader records the delay: arrival time minus send time.
5. **Repeat** for every step (50 steps per run).
6. **Write the CSV.** One row per step and sender.

### Example: 17 drones, seed 1, drone 0 is leader, first step

| Arrival order | Drone | Distance to leader [m] | Delay [ms] |
|---:|---:|---:|---:|
| 1 | 7 | 110.7 | 0.97 |
| 2 | 14 | 51.2 | 1.51 |
| 3 | 6 | 21.9 | 2.04 |
| 4 | 4 | 34.9 | 2.58 |
| ... | ... | ... | ... |
| 15 | 3 | 66.6 | 9.64 |
| 16 | 13 | 47.9 | 10.34 |

Two things to see in this table:

- The reports arrive one per turn on the channel, usually 0.53 ms apart. Two gaps are about 1 ms, where the
  random back-off added a wait. The last of 16 reports arrives after about 10 ms. More drones means more
  turns, so the last report arrives later.
- The arrival order has nothing to do with distance: drone 7, the farthest, arrives first. Inside the 100 m cube
  the signal is always strong enough. The delay comes from waiting for the channel, not from distance.

Over all 50 steps of this run, the last report of a step arrives after 10.2 ms on average and 12.3 ms at worst.
All reports are in time.

## How to run it

**From the notebook (normal way).** Run section 2 of `notebook.ipynb`. It runs every swarm size, seed and leader
(545 runs, about 2 minutes on 8 cores) and caches the results in `results/ns3/`. The results are not committed,
so the first run on a new machine recomputes them. The `sky-ns3:3.42` image must exist first:

```bash
make ns3-image
```

**One run by hand.** Useful to try a setting or to show a single run:

```bash
mkdir -p out && docker run --rm -v "$PWD/out:/out" sky-ns3:3.42 swarmnet --pos="0,0,0;50,0,0;0,50,0" --leader=0 --steps=5 --RngRun=1 --outFile=/out/run.csv
```

### Arguments

| Argument | Default | Meaning |
|---|---|---|
| `--pos` | (required) | drone positions in metres: `x,y,z;x,y,z;...` |
| `--leader` | 0 | the drone that receives the reports |
| `--steps` | 50 | number of SwarmRaft steps |
| `--stepMs` | 200 | time between steps [ms] |
| `--collectMs` | 50 | the leader decides this long after the step starts [ms] |
| `--reportBytes` | 300 | UDP payload of one report, 12 to 1472 bytes |
| `--wifiMode` | `OfdmRate6Mbps` | 802.11a data rate |
| `--txPowerDbm` | 16 | transmit power [dBm] |
| `--pathLossExp` | 2 | path loss exponent (2 = free space, higher = more loss, for example near buildings) |
| `--RngRun` | 1 | random stream (Wi-Fi back-off). The notebook sets it to the seed. |
| `--outFile` | `swarmnet.csv` | where the CSV is written |

### Output CSV

| Column | Meaning |
|---|---|
| `step` | step number, from 0 |
| `src` | the drone that sent the report |
| `leader` | the drone that received it |
| `distance_m` | distance between the two drones [m] |
| `received` | 1 if the report arrived, 0 if not |
| `delay_ms` | arrival time minus send time [ms], `nan` if the report did not arrive |
| `in_time` | 1 if the report arrived within `--collectMs` |

## Results

- For the paper's swarm sizes (n ≤ 17), every report is in time. At n = 17, the last report of a step arrives
  after 10.4 ms on average. In the slowest step of all runs, it arrives after 15.1 ms. The perfect-communication
  assumption holds for the reports at these sizes.
- The delay grows faster than n, for two reasons. The drones take turns on one channel. Also, a report gets longer
  with n, because it holds one range per drone. It grows from 137 B at n = 5 to 417 B at n = 40. Each sender adds 0.54 ms to the
  last arrival at n = 5 and 1.03 ms at n = 40.
- At n = 40 the last report arrives after 40 ms on average. The worst step of a run is 46 ms on average, and the
  slowest step of all is 53 ms, after the 50 ms deadline. 5 of 390,000 reports arrive late. No report is lost.
- The leader matters a little. The notebook picks the best and the worst leader of each swarm on the even steps.
  It measures them on the odd steps, so that random back-off cannot pick them. The worst leader's last report
  then arrives 6 to 8 % later on average. For n ≥ 17 it is later in every swarm, by 3 to 15 %.

## Limits

- Only the reports are on the air. Raft's heartbeats and the leader's decision would add traffic.
- The channel has no random fading.
- The drones do not move.
- Every drone reaches the leader in one hop. A mesh network (802.11s, OLSR or AODV) is planned as a later
  experiment. The ns-3 image already contains those modules.
- ns-3 only carries the range measurements. Their accuracy is a noise setting in the Python code.
