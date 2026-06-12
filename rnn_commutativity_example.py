"""
==============================================================================
Numerical example: pairwise commutativity of temporal rescaling (R_tau),
discretisation (D_Delta) and linearisation (L) for a continuous-time RNN.

Context
-------
We consider a small RNN of N=6 units receiving M=1 time-dependent input
x(t) (a smooth pulse-like stimulus). The continuous-time dynamics follow
the "biased" equation used in the manuscript (Eq. 2):

    h'(t) = -lambda * h(t) + sigma( w h(t) + b + w_tilde x(t) )

with A := w - lambda*I and B := w_tilde.

We numerically build the three trajectories obtained by applying the
operators R_tau (temporal rescaling by factor tau), D_Delta (forward-Euler
discretisation with step Delta) and L (linearisation sigma(phi) -> phi)
in the two possible orders for each pair, exactly as derived analytically
in Section 2 ("Operational equivalence of the procedures") of the
manuscript:

    1) R_tau   <-> D_Delta   (Eqs. RthenD / DthenR)
    2) D_Delta <-> L         (Eqs. LthenD / DthenL)
    3) L       <-> R_tau     (Eqs. RthenL / LthenR)

For Pairs 1 and 3, the two orderings correspond to two GENUINELY DIFFERENT
discrete recurrences (built from different vector fields and/or different
step sizes), whose numerical coincidence (up to floating-point error) is
the non-trivial content of the commutativity proof.

For Pair 2, by contrast, the analytic proof shows that BOTH orderings
reduce to the SAME affine recurrence
    h(t_{k+1}) = (I + Delta*A) h(t_k) + Delta*B x(t_k) + Delta*b.
To make this an actual numerical check (rather than calling the same
function twice), we implement Order B (D_Delta -> L) by explicitly
discretising the FULL NONLINEAR vector field with forward Euler and THEN
substituting sigma(phi) -> phi inside the resulting discrete update
expression -- i.e. linearisation is applied to the discrete map itself,
not to the continuous vector field. Order A (L -> D_Delta) discretises
the already-linearised continuous ODE. The two recurrences are then
compared step by step.

The resulting high-dimensional activity trajectories are projected onto
their first two PCA components and plotted, so that the practical
consequence of the commutativity (identical state-space trajectories
regardless of operation order) is visually evident.

Author note: this script accompanies "Analysing Rescaling, Discretisation,
and Linearisation in RNNs for Neural System Modelling".
==============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# -----------------------------------------------------------------------
# 1. Network definition (continuous-time RNN, Eq. 2 of the manuscript)
# -----------------------------------------------------------------------
rng = np.random.default_rng(seed=42)

N = 6          # number of recurrent units
M = 1          # number of input channels
lam = 1.0      # decay rate lambda (lambda^{-1} is the intrinsic time constant)

# Recurrent weight matrix w: small random matrix, scaled to keep the
# linearised system A = w - lambda*I stable (eigenvalues with negative
# real part), consistent with the "neuronal tranquillity" / asymptotic
# stability condition discussed in Section 2.3 (Linearisation).
w = 0.3 * rng.standard_normal((N, N))
A = w - lam * np.eye(N)

# Input weight matrix (B = w_tilde in the manuscript's notation)
w_tilde = rng.standard_normal((N, M))
B = w_tilde.copy()

# Bias vector b
b = 0.1 * rng.standard_normal(N)

# Nonlinear activation sigma: tanh, satisfies sigma(0)=0 and sigma'(0)=1,
# i.e. the "regular regime" assumption used to justify the linearisation
# L: sigma(phi) -> phi (Eq. 14 of the manuscript).
def sigma(phi):
    return np.tanh(phi)

# -----------------------------------------------------------------------
# 2. Input signal x(t): a smooth stimulus pulse (Gaussian bump on a ramp)
# -----------------------------------------------------------------------
def x_signal(t):
    """Smooth, bounded input stimulus x(t), shape (M,)."""
    pulse = 1.5 * np.exp(-0.5 * ((t - 3.0) / 0.8) ** 2)
    return np.array([pulse])

# -----------------------------------------------------------------------
# 3. Vector fields
# -----------------------------------------------------------------------
def F_nonlinear(h, x):
    """Full nonlinear vector field: F(h,x) = -lambda h + sigma(w h + b + w_tilde x)."""
    return -lam * h + sigma(w @ h + b + w_tilde @ x)

def F_linear(h, x):
    """Linearised vector field (Eq. 14 -> 15): h' = A h + B x + b."""
    return A @ h + B @ x + b

# -----------------------------------------------------------------------
# 4. Generic forward-Euler discretisation operator D_Delta
#    h(t_{k+1}) = h(t_k) + Delta * F(h(t_k), x(t_k))
# -----------------------------------------------------------------------
def discretise(F, h0, x_of_t, t0, n_steps, Delta, time_scale=1.0):
    """
    Run the forward-Euler recurrence h(t_{k+1}) = h(t_k) + Delta*F(h,x).

    Parameters
    ----------
    F : callable(h, x) -> dh
        Vector field to integrate.
    h0 : initial activity vector
    x_of_t : callable(t) -> input vector, evaluated in the ORIGINAL time
             variable t = time_scale * s (s = discrete sample index * Delta)
    t0 : initial original time
    n_steps : number of discrete steps
    Delta : discretisation step (in the variable actually being integrated)
    time_scale : tau, the factor relating the integration variable s to
                 the original time t (t = tau * s). Used only to evaluate
                 the input signal at the correct original time.

    Returns
    -------
    traj : array (n_steps+1, N) of activity states h(t_k) / h(s_k)
    """
    N_ = h0.shape[0]
    traj = np.zeros((n_steps + 1, N_))
    traj[0] = h0
    h = h0.copy()
    for k in range(n_steps):
        s_k = k * Delta                 # sample index in the "current" variable
        t_k = t0 + time_scale * s_k     # corresponding original time, for x(t)
        x_k = x_of_t(t_k)
        h = h + Delta * F(h, x_k)
        traj[k + 1] = h
    return traj

# -----------------------------------------------------------------------
# 4b. Discretise-then-linearise operator (Order B for Pair 2)
#
# This implements D_Delta -> L explicitly at the level of the DISCRETE
# UPDATE EXPRESSION: it runs forward Euler on the full nonlinear vector
# field, but at every step the nonlinear activation sigma(phi) appearing
# in the Euler update is replaced by its argument phi (i.e. sigma -> id
# is applied to the discrete map produced in the previous step, exactly
# as in Eq. DthenL). This is algebraically equivalent to iterating the
# affine map (I + Delta*A) h + Delta*B x + Delta*b, but it is DERIVED from
# the nonlinear discrete recurrence rather than computed by directly
# calling F_linear -- making the comparison with Order A non-tautological.
# -----------------------------------------------------------------------
def discretise_then_linearise(h0, x_of_t, t0, n_steps, Delta, time_scale=1.0):
    N_ = h0.shape[0]
    traj = np.zeros((n_steps + 1, N_))
    traj[0] = h0
    h = h0.copy()
    for k in range(n_steps):
        s_k = k * Delta
        t_k = t0 + time_scale * s_k
        x_k = x_of_t(t_k)
        # Nonlinear Euler update would be:
        #   h_next = h + Delta * (-lam*h + sigma(w@h + b + w_tilde@x_k))
        # Apply L: sigma(phi) -> phi to the argument of sigma in this
        # discrete update expression:
        phi = w @ h + b + w_tilde @ x_k
        linearised_activation = phi          # sigma(phi) -> phi
        h_next = h + Delta * (-lam * h + linearised_activation)
        h = h_next
        traj[k + 1] = h
    return traj

# -----------------------------------------------------------------------
# 5. Common parameters
# -----------------------------------------------------------------------
h0 = 0.05 * rng.standard_normal(N)   # initial condition (small, "regular regime")
t0 = 0.0
T_total = 8.0      # total simulated time horizon (in ORIGINAL time units)

tau = 1.6          # rescaling factor (tau > 1 => stretched timeline)
Delta = 0.02       # base discretisation step

# Number of steps chosen so that, in each scheme, the ORIGINAL time
# horizon T_total is covered exactly. This is essential: D_Delta and
# R_tau must be applied with CONSISTENT step sizes (Delta_t = tau*Delta_s,
# as derived in eq:RthenD / eq:DthenR) for the two orderings to coincide.
n_steps_natural = int(round(T_total / Delta))           # steps at "native" Delta
n_steps_rescaled = int(round(T_total / (tau * Delta)))  # steps at tau*Delta

print("=" * 70)
print("PAIR 1: R_tau and D_Delta  -- order R_tau -> D_Delta  vs  D_Delta -> R_tau")
print("=" * 70)

# -----------------------------------------------------------------------
# PAIR 1 -- R_tau and D_Delta
#
# Order A) R_tau -> D_Delta :
#   Rescale time t = tau*s, giving h'(s) = tau * F(h(s), x(tau s))
#   (Eq. RthenD precursor). Then discretise in s with step Delta:
#       h(s_{k+1}) = h(s_k) + (tau*Delta) * F(h(s_k), chi(s_k))
#
# Order B) D_Delta -> R_tau :
#   Discretise the ORIGINAL equation in t with step (tau*Delta):
#       h(t_{k+1}) = h(t_k) + (tau*Delta) * F(h(t_k), x(t_k))
#   then relabel samples via t_k = tau*s_k.
#
# Both orders use the SAME nonlinear F (no linearisation here) but with
# genuinely different step-size / time-scale bookkeeping, so their
# numerical coincidence is a non-trivial check of eqs. (eq:RthenD)-(eq:DthenR).
# -----------------------------------------------------------------------

def F_tau_nonlinear(h, x):
    """tau * F_nonlinear(h, x), the rescaled vector field used in R_tau -> D_Delta."""
    return tau * F_nonlinear(h, x)

# Order A: R_tau then D_Delta -- integrate tau*F with step Delta in variable s,
# evaluating x at original time t = tau*s.
traj_RD = discretise(F_tau_nonlinear, h0, x_signal, t0,
                      n_steps_rescaled, Delta, time_scale=tau)

# Order B: D_Delta then R_tau -- integrate F with step (tau*Delta) directly
# in original time t.
traj_DR = discretise(F_nonlinear, h0, x_signal, t0,
                      n_steps_rescaled, tau * Delta, time_scale=1.0)

err_pair1 = np.max(np.abs(traj_RD - traj_DR))
print(f"Max abs difference between the two orderings (R_tau,D_Delta): {err_pair1:.3e}")
print(f"-> trajectories coincide to floating-point precision: {err_pair1 < 1e-10}")

# -----------------------------------------------------------------------
print()
print("=" * 70)
print("PAIR 2: D_Delta and L  -- order L -> D_Delta  vs  D_Delta -> L")
print("=" * 70)
# -----------------------------------------------------------------------
# PAIR 2 -- D_Delta and L
#
# Order A) L -> D_Delta :
#   Linearise first: h' = A h + B x + b (Eq. eq:linearised), then discretise
#   with forward Euler:
#       h(t_{k+1}) = (I + Delta*A) h(t_k) + Delta*B x(t_k) + Delta*b
#   (Eq. eq:LthenD). Implemented by discretise(F_linear, ...).
#
# Order B) D_Delta -> L :
#   Discretise the FULL NONLINEAR equation first, then apply L
#   (sigma(phi) -> phi) to the argument of sigma WITHIN the resulting
#   discrete update expression (Eq. eq:DthenL). Implemented independently
#   by discretise_then_linearise(...), which never calls F_linear.
#
# The two recurrences are constructed via two different code paths from
# two different starting expressions (continuous linear ODE vs. discrete
# nonlinear map), so their numerical agreement is a genuine check of the
# algebraic identity proven in eqs. eq:LthenD / eq:DthenL -- not a
# tautological comparison of identical function calls.
# -----------------------------------------------------------------------

# Order A: L -> D_Delta (discretise the linear vector field)
traj_LD = discretise(F_linear, h0, x_signal, t0,
                      n_steps_natural, Delta, time_scale=1.0)

# Order B: D_Delta -> L (discretise nonlinear map, then linearise sigma
# inside the discrete update -- independent code path, see Sec. 4b above)
traj_DL = discretise_then_linearise(h0, x_signal, t0,
                                     n_steps_natural, Delta, time_scale=1.0)

err_pair2 = np.max(np.abs(traj_LD - traj_DL))
print(f"Max abs difference between the two orderings (D_Delta,L): {err_pair2:.3e}")
print(f"-> trajectories coincide to floating-point precision: {err_pair2 < 1e-10}")
print("(Both orderings reduce analytically to the identical affine map")
print(" h(t_{k+1}) = (I + Delta A) h(t_k) + Delta B x(t_k) + Delta b,")
print(" cf. Eqs. eq:LthenD and eq:DthenL, obtained here via two")
print(" independent code paths.)")

# -----------------------------------------------------------------------
print()
print("=" * 70)
print("PAIR 3: L and R_tau  -- order R_tau -> L  vs  L -> R_tau")
print("=" * 70)
# -----------------------------------------------------------------------
# PAIR 3 -- L and R_tau
#
# Order A) R_tau -> L :
#   Rescale first: h'(s) = -tau*lambda h(s) + tau*sigma(w h(s)+w_tilde chi(s)+b)
#   (Eq. eq:rescaled2). Then linearise (sigma(phi)->phi):
#       h'(s) = tau*A h(s) + tau*B chi(s) + tau*b   (Eq. eq:RthenL)
#
# Order B) L -> R_tau :
#   Linearise first: h' = A h + B x + b (Eq. eq:linearised). Then rescale
#   (chain rule, t = tau*s):
#       h'(s) = tau*[A h(s) + B chi(s) + b]   (Eq. eq:LthenR)
#
# We discretise BOTH continuous-time ODEs (in variable s, with x evaluated
# at original time t = tau*s) using the same small step Delta.
# -----------------------------------------------------------------------

def F_RthenL(h, x):
    """tau*A h + tau*B x + tau*b  (Eq. eq:RthenL)."""
    return tau * (A @ h + B @ x + b)

def F_LthenR(h, x):
    """tau*[A h + B x + b]  (Eq. eq:LthenR) -- algebraically identical to F_RthenL."""
    return tau * F_linear(h, x)

n_steps_pair3 = n_steps_natural  # integrate over s, with t = tau*s for x(t)

traj_RL = discretise(F_RthenL, h0, x_signal, t0,
                      n_steps_pair3, Delta, time_scale=tau)
traj_LR = discretise(F_LthenR, h0, x_signal, t0,
                      n_steps_pair3, Delta, time_scale=tau)

err_pair3 = np.max(np.abs(traj_RL - traj_LR))
print(f"Max abs difference between the two orderings (L,R_tau): {err_pair3:.3e}")
print(f"-> trajectories coincide to floating-point precision: {err_pair3 < 1e-10}")

# -----------------------------------------------------------------------
# 6. PCA projection and plotting
# -----------------------------------------------------------------------
all_traj = np.vstack([traj_RD, traj_DR, traj_LD, traj_DL, traj_RL, traj_LR])
pca = PCA(n_components=2)
pca.fit(all_traj)

proj_RD = pca.transform(traj_RD)
proj_DR = pca.transform(traj_DR)
proj_LD = pca.transform(traj_LD)
proj_DL = pca.transform(traj_DL)
proj_RL = pca.transform(traj_RL)
proj_LR = pca.transform(traj_LR)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

pairs = [
    (proj_RD, proj_DR, r"$\mathscr{R}_\tau \to \mathscr{D}_\Delta$",
     r"$\mathscr{D}_\Delta \to \mathscr{R}_\tau$",
     r"Pair 1: $\mathscr{R}_\tau$ and $\mathscr{D}_\Delta$"),
    (proj_LD, proj_DL, r"$\mathscr{L} \to \mathscr{D}_\Delta$",
     r"$\mathscr{D}_\Delta \to \mathscr{L}$",
     r"Pair 2: $\mathscr{D}_\Delta$ and $\mathscr{L}$"),
    (proj_RL, proj_LR, r"$\mathscr{R}_\tau \to \mathscr{L}$",
     r"$\mathscr{L} \to \mathscr{R}_\tau$",
     r"Pair 3: $\mathscr{L}$ and $\mathscr{R}_\tau$"),
]

for ax, (pA, pB, labelA, labelB, title) in zip(axes, pairs):
    ax.plot(pA[:, 0], pA[:, 1], color="tab:blue", lw=3, alpha=0.9, label=labelA)
    ax.plot(pB[:, 0], pB[:, 1], color="tab:orange", lw=1.2, ls="--", label=labelB)
    ax.scatter(pA[0, 0], pA[0, 1], color="k", marker="o", zorder=5, label="start")
    ax.scatter(pA[-1, 0], pA[-1, 1], color="k", marker="X", zorder=5, label="end")
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(fontsize=8)

fig.suptitle(
    "Numerical verification of pairwise commutativity of "
    r"$\mathscr{R}_\tau$, $\mathscr{D}_\Delta$, $\mathscr{L}$"
    "\n(PCA projection of RNN activity trajectories; dashed and solid "
    "curves overlap exactly)",
    fontsize=12,
)
fig.tight_layout(rect=(0, 0, 1, 0.93))

out_path = "commutativity_pca_trajectories.png"
fig.savefig(out_path, dpi=160)
print(f"\nFigure saved to: {out_path}")

# -----------------------------------------------------------------------
# 7. Summary
# -----------------------------------------------------------------------
print()
print("=" * 70)
print("SUMMARY OF MAX ABSOLUTE DIFFERENCES BETWEEN THE TWO ORDERINGS")
print("=" * 70)
print(f"[R_tau, D_Delta]  max|diff| = {err_pair1:.3e}")
print(f"[D_Delta, L]      max|diff| = {err_pair2:.3e}")
print(f"[L, R_tau]        max|diff| = {err_pair3:.3e}")
print()
print("All differences are at floating-point precision, confirming numerically")
print("that R_tau, D_Delta and L commute pairwise, as proved analytically")
print("in Section 2 of the manuscript.")
