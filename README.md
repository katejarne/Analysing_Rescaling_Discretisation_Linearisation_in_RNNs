This script provides a concrete numerical example for the theoretical results presented in
[*Analysing Rescaling, Discretisation, and Linearisation in RNNs for Neural System Modelling*](https://arxiv.org/abs/2312.15974)
(arXiv:2312.15974). It implements a continuous‑time RNN and verifies the pairwise
commutativity of temporal rescaling (\(\mathscr{R}_\tau\)), forward‑Euler discretisation
(\(\mathscr{D}_\Delta\)), and linearisation (\(\mathscr{L}\)) by generating discrete activity
trajectories under both possible orders of each pair. The trajectories coincide to the machine
precision, and their PCA projections overlap exactly, numerically confirming the analytical
proofs of the paper.
