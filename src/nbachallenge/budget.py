"""The challenge budget: expected values of challenging when a challenge spent now cannot be used on a later call of the
same game.

Each team-game's window calls (time order) form a short sequence. A coach in state h holds a challenge:
- before 2023-24, h = 0: any challenge spends it; a failure also costs the timeout, T points;
- from 2023-24, h = 0 is the first challenge (a success earns a second, the timeout returned; a failure costs the
  timeout and ends the challenges) and h = 1 the second (its timeout is lost even if it succeeds; it ends the
  challenges either way; NBA 2023: "a team will not retain the timeout used to initiate its second Challenge even if
  the Challenge is successful").
A corrected call is worth G points. The coach sees evidence N(+D/2, 1) on an incorrect call and N(-D/2, 1) on a
correct one, with prior q that the call is incorrect, and knows how many window calls are still to come and their
q, D and G (it does not know their truth), an approximation that overstates the value of holding a challenge a
little. W[h][j] is the expected value of the rest of the game's window from call j on, holding h.

Optimal policy: at call j in state h, challenge when the posterior pi that the call is incorrect satisfies
pi (A_h + W_next) - (1 - pi) T >= W_h (not challenging keeps W_h at j + 1), with A_h = G (G - T in the second-
challenge state) and W_next the value of the state a success leads to (the second challenge, or nothing). So
pi >= (W_h + T) / (A_h + W_next + T). With one call and no later ones the first challenge's is the static cutoff at L = T, T / (G + T), and the
second's is T / G.

Arrays are (games, J) with `valid` marking real calls (shorter games padded at the end).
"""

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import brentq
from scipy.stats import norm

ERA2 = "2023-24"


@dataclass(frozen=True)
class Games:
    q: np.ndarray      # (N, J) prior that the call is incorrect
    D: np.ndarray      # (N, J) skill (d') at the call
    G: np.ndarray      # (N, J) points of a corrected call
    sig: np.ndarray    # (N, J) bool, the call is incorrect
    valid: np.ndarray  # (N, J) bool, a real call
    post: np.ndarray   # (N,) bool, 2023-24 or later
    start: np.ndarray  # (N,) int: 0 first (or only) challenge held, 1 second challenge held, -1 none held
    row: np.ndarray    # (N, J) int, row of the call in the frame given to pack (-1 on padding)


def pack(f: pl.DataFrame, D: np.ndarray, G: np.ndarray, q: np.ndarray) -> Games:
    """Team-game sequences from window calls f (game_id, team, season, period, clock_sec, signal, ch_left, n_prior),
    with per-row D, G and q. The starting state is the team's record at its first window call: no challenge held,
    the first (or, before 2023-24, the only) one, or the second."""
    x = (f.select("game_id", "team", "season", "period", "clock_sec", "signal", "ch_left", "n_prior").with_row_index("_r")
         .with_columns((pl.col("period") * 1000 - pl.col("clock_sec")).alias("_k"))
         .sort("game_id", "team", "_k", "_r"))
    keys = x.select("game_id", "team").unique(maintain_order=True).with_row_index("_g")
    x = x.join(keys, on=["game_id", "team"], how="left").with_columns(pl.int_range(pl.len()).over("game_id", "team").alias("_j"))
    n, J = int(x["_g"].max()) + 1, int(x["_j"].max()) + 1
    gi, ji, ri = x["_g"].to_numpy(), x["_j"].to_numpy(), x["_r"].to_numpy()
    out = {k: np.zeros((n, J)) for k in ("q", "D", "G")}
    sig, valid, row = np.zeros((n, J), bool), np.zeros((n, J), bool), np.full((n, J), -1)
    out["q"][gi, ji], out["D"][gi, ji], out["G"][gi, ji] = q[ri], D[ri], G[ri]
    out["q"][~np.isin(np.arange(n * J), gi * J + ji).reshape(n, J)] = 0.5  # padding: harmless finite values
    out["D"][out["D"] == 0] = 1.0
    sig[gi, ji], valid[gi, ji], row[gi, ji] = x["signal"].to_numpy(), True, ri
    first = x.filter(pl.col("_j") == 0).sort("_g")
    post = (first["season"] >= ERA2).to_numpy()
    start = np.where(~first["ch_left"].to_numpy(), -1, np.where(post & (first["n_prior"].to_numpy() >= 1), 1, 0))
    return Games(out["q"], out["D"], out["G"], sig, valid, post, start, row)


def _rates(pstar: np.ndarray, q: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P(challenge | incorrect), P(challenge | correct) at a posterior cutoff pstar (0 or less: always; 1 or more: never)."""
    ps = np.clip(pstar, 1e-15, 1 - 1e-15)
    x = (np.log(ps / (1 - ps)) - np.log(q / (1 - q))) / D
    H, F = norm.sf(x - D / 2), norm.sf(x + D / 2)
    H, F = np.where(pstar <= 0, 1.0, np.where(pstar >= 1, 0.0, H)), np.where(pstar <= 0, 1.0, np.where(pstar >= 1, 0.0, F))
    return H, F


def _stakes(g: Games, T: float, W: np.ndarray, j: int, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """At call j in state h: the payoff of a success (A_h + W_next), of a failure (-T) and of not challenging (W_h)."""
    second = g.post & (h == 1)
    A = g.G[:, j] - np.where(second, T, 0.0)
    W_next = np.where(g.post & (h == 0), W[:, j + 1, 1], 0.0)
    return A + W_next, np.full(A.shape, -T), W[:, j + 1, h]


def backward(g: Games, T: float, fixed: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Values W (N, J + 1, 2) and challenge rates H, F (N, J, 2) by state. fixed = (H, F), each (N, J): evaluate that
    policy (the same in both states) instead of the optimal one."""
    N, J = g.q.shape
    W = np.zeros((N, J + 1, 2))
    H, F = np.zeros((N, J, 2)), np.zeros((N, J, 2))
    for j in range(J - 1, -1, -1):
        for h in (0, 1):
            succ, fail, stay = _stakes(g, T, W, j, h)
            if fixed is None:
                with np.errstate(divide="ignore", invalid="ignore"):  # padding (G = 0) at T = 0; masked below
                    hj, fj = _rates(np.nan_to_num((stay - fail) / (succ - fail), nan=1.0), g.q[:, j], g.D[:, j])
            else:
                hj, fj = fixed[0][:, j], fixed[1][:, j]
            q = g.q[:, j]
            v = q * (hj * succ + (1 - hj) * stay) + (1 - q) * (fj * fail + (1 - fj) * stay)
            W[:, j, h] = np.where(g.valid[:, j], v, stay)
            H[:, j, h], F[:, j, h] = np.where(g.valid[:, j], hj, 0.0), np.where(g.valid[:, j], fj, 0.0)
    return W, H, F


def forward(g: Games, H: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """State probabilities P (N, J, 2) at each call, given its truth, and the expected challenge at it chal (N, J)."""
    N, J = g.q.shape
    P = np.zeros((N, J, 2))
    cur = np.zeros((N, 2))
    cur[g.start == 0, 0], cur[g.start == 1, 1] = 1.0, 1.0
    chal = np.zeros((N, J))
    for j in range(J):
        P[:, j] = cur
        pc = np.where(g.sig[:, j, None], H[:, j], F[:, j]) * g.valid[:, j, None]
        c = cur * pc
        chal[:, j] = c.sum(axis=1)
        nxt = cur - c
        nxt[:, 1] += np.where(g.post & g.sig[:, j], c[:, 0], 0.0)
        cur = nxt
    return P, chal


def miss_share(g: Games, P: np.ndarray, chal: np.ndarray) -> float:
    """Among incorrect calls at which the coach still holds a challenge, the expected share left unchallenged (the
    observed miss share's definition)."""
    m = g.valid & g.sig
    hold = P.sum(axis=2)
    return float((hold - chal)[m].sum() / hold[m].sum())


def uncorrected_share(g: Games, chal: np.ndarray) -> float:
    """Among incorrect calls of the team-games that start the window with a challenge, the share not corrected, passed
    up or met after the challenges were spent: one population for every policy."""
    m = g.valid & g.sig & (g.start[:, None] >= 0)
    return 1 - float(chal[m].sum()) / float(m.sum())


def optimal_miss_share(g: Games, T: float) -> float:
    _, H, F = backward(g, T)
    return miss_share(g, *forward(g, H, F))


def T_matching(g: Games, target: float, hi: float = 5.0) -> float:
    """The timeout value T at which the optimal miss share equals target."""
    return float(brentq(lambda T: optimal_miss_share(g, T) - target, 0.0, hi, xtol=1e-6))


def grid(g: Games, v: np.ndarray, fill: float = 0.0) -> np.ndarray:
    """Per-row values v of the frame given to pack, laid out (N, J)."""
    return np.where(g.valid, v[np.maximum(g.row, 0)], fill)


def threshold_policy(g: Games, B: np.ndarray, sd_b: float) -> tuple[np.ndarray, np.ndarray]:
    """Challenge rates (H, F), each (N, J), of coaches who challenge when the likelihood ratio exceeds exp(B), B the
    log threshold per call (N, J), integrated over coaches' threshold effects N(0, sd_b)."""
    s = np.sqrt(1 + sd_b ** 2 / g.D ** 2)
    return norm.cdf((g.D / 2 - B / g.D) / s), norm.cdf((-g.D / 2 - B / g.D) / s)


def impulses(g: Games, T: float, Hf: np.ndarray, Ff: np.ndarray, lam: float = 2.0, phi: float = 1.0,
             option_loss: bool = True) -> tuple[float, float]:
    """Expected impulses (Selten, Abbink and Cox 2005) under the policy (Hf, Ff), with the budget: toward challenging,
    phi x the forgone value of each miss (a success's payoff minus the value of holding on: A_h + W_next - W_h); toward
    not challenging, the loss on each failed challenge (the value of holding on minus the failure's: W_h + T) weighted lam.
    With option_loss False only the timeout T is a loss: W_h, the later use of the challenge, is a gain forgone and
    counts once (Selten, Abbink and Cox measure a loss as a negative payoff, which leaves both conventions open)."""
    W, H, F = backward(g, T, (Hf, Ff))
    P, _ = forward(g, H, F)
    up = down = 0.0
    for j in range(g.q.shape[1]):
        for h in (0, 1):
            succ, fail, stay = _stakes(g, T, W, j, h)
            inc, cor = g.valid[:, j] & g.sig[:, j], g.valid[:, j] & ~g.sig[:, j]
            down += phi * float((P[inc, j, h] * (1 - H[inc, j, h]) * np.maximum(succ - stay, 0.0)[inc]).sum())
            loss = lam * (stay - fail) if option_loss else lam * -fail + stay
            up += float((P[cor, j, h] * F[cor, j, h] * loss[cor]).sum())
    return down, up


def impulse_balance(g: Games, T: float, B: np.ndarray, sd_b: float, lam: float = 2.0, phi: float = 1.0,
                    option_loss: bool = True) -> dict:
    """The common shift k of every log threshold at which the two impulses balance, and the miss share there."""
    def gap(k: float) -> float:
        down, up = impulses(g, T, *threshold_policy(g, B + k, sd_b), lam, phi, option_loss)
        return down - up
    k = float(brentq(gap, -30.0, 30.0, xtol=1e-9))
    Hf, Ff = threshold_policy(g, B + k, sd_b)
    _, H, F = backward(g, T, (Hf, Ff))
    return {"shift": k, "miss_share": miss_share(g, *forward(g, H, F))}


def balancing_perception(g: Games, T: float, B: np.ndarray, sd_b: float, lam: float = 2.0, option_loss: bool = True) -> float:
    """The share of misses a coach must perceive for the impulses to balance at the thresholds given."""
    down, up = impulses(g, T, *threshold_policy(g, B, sd_b), lam, 1.0, option_loss)
    return up / down


def call_stakes(g: Games, T: float, B: np.ndarray, sd_b: float, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per call (N, J), in the state the coach actually held (state (N, J): 0, 1, or -1 for none), the forgone value of
    leaving it unchallenged if incorrect (A_h + W_next - W_h) and the loss of a failed challenge (W_h + T), with the
    values W of the fitted thresholds' policy."""
    W, _, _ = backward(g, T, threshold_policy(g, B, sd_b))
    N, J = g.q.shape
    forgone, loss = np.zeros((N, J)), np.zeros((N, J))
    for j in range(J):
        for h in (0, 1):
            succ, fail, stay = _stakes(g, T, W, j, h)
            m = state[:, j] == h
            forgone[m, j], loss[m, j] = (succ - stay)[m], (stay - fail)[m]
    return forgone, loss
