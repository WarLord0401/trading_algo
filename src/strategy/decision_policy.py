"""Sub-Phase 1.5: Independent Buy, Hold, Reduce, Exit, Short, Hedge, and No-Trade Policy.

Separates model probabilities from trading decisions so portfolio Exit/Reduce
never auto-converts into a Short, and Shorts are independently gated by F&O
eligibility, liquidity, and gap constraints.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Decision(str, Enum):
    BUY = "BUY"
    HOLD = "HOLD"
    REDUCE = "REDUCE"
    EXIT = "EXIT"
    SHORT = "SHORT"
    HEDGE = "HEDGE"
    NO_TRADE = "NO_TRADE"


@dataclass(frozen=True)
class SignalInput:
    ticker: str
    p_rise: float
    p_fall: float
    p_neutral: float
    in_portfolio: bool
    is_fno: bool
    news_score_7d: float = 0.0
    avg_turnover_inr: float = 0.0
    overnight_gap_pct: float | None = None
    prob_thresh: float = 0.55
    allow_hedge: bool = False


@dataclass(frozen=True)
class DecisionResult:
    ticker: str
    decision: Decision
    confidence: float
    reason: str


def evaluate_decision(sig: SignalInput) -> DecisionResult:
    """Map model probabilities & constraints into an independent trading decision."""
    if sig.in_portfolio:
        # Portfolio holdings: Exit / Reduce applies regardless of F&O eligibility.
        # Never automatically convert an Exit into a Short.
        if sig.p_fall >= max(sig.prob_thresh, 0.58) or (
            sig.p_fall >= sig.prob_thresh and sig.news_score_7d <= -0.15
        ):
            if sig.allow_hedge and sig.is_fno:
                return DecisionResult(
                    sig.ticker,
                    Decision.HEDGE,
                    sig.p_fall,
                    f"High downside risk (P_Fall={sig.p_fall:.1%}, News7d={sig.news_score_7d:+.2f}); F&O hedge permitted",
                )
            return DecisionResult(
                sig.ticker,
                Decision.EXIT,
                sig.p_fall,
                f"Exit holding (P_Fall={sig.p_fall:.1%}, News7d={sig.news_score_7d:+.2f})",
            )

        if sig.p_fall >= 0.45 and sig.p_fall > sig.p_rise:
            return DecisionResult(
                sig.ticker,
                Decision.REDUCE,
                sig.p_fall,
                f"Trim/reduce position (P_Fall={sig.p_fall:.1%} > P_Rise={sig.p_rise:.1%})",
            )

        return DecisionResult(
            sig.ticker,
            Decision.HOLD,
            sig.p_neutral,
            f"No strong downside trigger (P_Fall={sig.p_fall:.1%})",
        )

    # Non-portfolio instruments: independent Buy vs. Short vs. No-Trade
    if sig.p_rise >= sig.prob_thresh and sig.p_rise > sig.p_fall:
        if sig.avg_turnover_inr < 10_000_000:
            return DecisionResult(
                sig.ticker, Decision.NO_TRADE, sig.p_rise, "Rejected BUY: insufficient daily turnover (< ₹1 Cr)"
            )
        if sig.overnight_gap_pct is not None and sig.overnight_gap_pct > 2.5:
            return DecisionResult(
                sig.ticker, Decision.NO_TRADE, sig.p_rise, f"Rejected BUY: gap up {sig.overnight_gap_pct:+.2f}% > +2.5%"
            )
        return DecisionResult(
            sig.ticker, Decision.BUY, sig.p_rise, f"Long entry qualified (P_Rise={sig.p_rise:.1%})"
        )

    if sig.p_fall >= sig.prob_thresh and sig.p_fall > sig.p_rise:
        if not sig.is_fno:
            return DecisionResult(
                sig.ticker, Decision.NO_TRADE, sig.p_fall, "Rejected SHORT: non-F&O stock cannot be held short multi-day"
            )
        if sig.avg_turnover_inr < 20_000_000:
            return DecisionResult(
                sig.ticker, Decision.NO_TRADE, sig.p_fall, "Rejected SHORT: insufficient F&O liquidity (< ₹2 Cr)"
            )
        if sig.overnight_gap_pct is not None and sig.overnight_gap_pct < -2.5:
            return DecisionResult(
                sig.ticker, Decision.NO_TRADE, sig.p_fall, f"Rejected SHORT: gap down {sig.overnight_gap_pct:+.2f}% < -2.5%"
            )
        return DecisionResult(
            sig.ticker, Decision.SHORT, sig.p_fall, f"F&O short qualified (P_Fall={sig.p_fall:.1%})"
        )

    return DecisionResult(
        sig.ticker,
        Decision.NO_TRADE,
        max(sig.p_rise, sig.p_fall, sig.p_neutral),
        f"Below confidence threshold {sig.prob_thresh:.0%}",
    )
