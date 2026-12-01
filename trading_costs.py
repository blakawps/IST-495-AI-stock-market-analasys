"""
Simulated trading costs for the paper-trading RL agent.

Assumptions:
- $0 broker commission
- SEC Section 31 sell-side fee
- FINRA TAF sell-side fee
- 5 basis points adverse slippage on BUY and SELL
"""

from __future__ import annotations


# =========================================================
# SETTINGS
# =========================================================

BROKER_COMMISSION_PER_SHARE = 0.0


# SEC Section 31:
# $20.60 per $1,000,000 sold.
SEC_SECTION31_RATE = (
    20.60 / 1_000_000.0
)


# FINRA Trading Activity Fee:
# $0.000195 per share sold
# maximum $9.79 per trade.
FINRA_TAF_PER_SHARE = 0.000195
FINRA_TAF_MAX_PER_TRADE = 9.79


# 5 basis points = 0.05%
#
# BUY fills slightly ABOVE observed market price.
# SELL fills slightly BELOW observed market price.
DEFAULT_SLIPPAGE_BPS = 5.0


# =========================================================
# EXECUTION PRICE
# =========================================================

def simulated_execution_price(
    *,
    side: str,
    market_price: float,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
) -> float:

    side = str(
        side
    ).upper()

    market_price = float(
        market_price
    )

    if market_price <= 0:
        return 0.0

    slippage_fraction = (
        float(slippage_bps)
        / 10_000.0
    )

    if side == "BUY":

        return (
            market_price
            * (
                1.0
                + slippage_fraction
            )
        )

    if side == "SELL":

        return (
            market_price
            * (
                1.0
                - slippage_fraction
            )
        )

    raise ValueError(
        f"Unsupported side: {side}"
    )


# =========================================================
# TRADE COST CALCULATION
# =========================================================

def calculate_trade_costs(
    *,
    side: str,
    market_price: float,
    shares: int,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
) -> dict:

    side = str(
        side
    ).upper()

    market_price = float(
        market_price
    )

    shares = int(
        shares
    )

    if (
        market_price <= 0
        or shares <= 0
    ):

        return {
            "side":
                side,

            "shares":
                shares,

            "market_price":
                market_price,

            "execution_price":
                0.0,

            "gross_value":
                0.0,

            "commission":
                0.0,

            "sec_fee":
                0.0,

            "finra_taf":
                0.0,

            "explicit_fees":
                0.0,

            "slippage_bps":
                float(
                    slippage_bps
                ),

            "slippage_cost":
                0.0,

            "total_friction":
                0.0,

            "cash_required":
                0.0,

            "net_proceeds":
                0.0,
        }


    execution_price = (
        simulated_execution_price(
            side=side,
            market_price=market_price,
            slippage_bps=slippage_bps,
        )
    )


    gross_value = (
        execution_price
        * shares
    )


    # =====================================================
    # COMMISSION
    # =====================================================

    commission = (
        shares
        * BROKER_COMMISSION_PER_SHARE
    )


    # =====================================================
    # SELL-SIDE REGULATORY FEES
    # =====================================================

    sec_fee = 0.0
    finra_taf = 0.0


    if side == "SELL":

        sec_fee = (
            gross_value
            * SEC_SECTION31_RATE
        )

        finra_taf = min(
            shares
            * FINRA_TAF_PER_SHARE,
            FINRA_TAF_MAX_PER_TRADE,
        )


    explicit_fees = (
        commission
        + sec_fee
        + finra_taf
    )


    # =====================================================
    # SLIPPAGE
    # =====================================================

    slippage_cost = (
        abs(
            execution_price
            - market_price
        )
        * shares
    )


    total_friction = (
        explicit_fees
        + slippage_cost
    )


    # =====================================================
    # CASH EFFECT
    # =====================================================

    if side == "BUY":

        cash_required = (
            gross_value
            + explicit_fees
        )

        net_proceeds = 0.0


    elif side == "SELL":

        cash_required = 0.0

        net_proceeds = (
            gross_value
            - explicit_fees
        )


    else:

        raise ValueError(
            f"Unsupported side: {side}"
        )


    return {
        "side":
            side,

        "shares":
            shares,

        "market_price":
            market_price,

        "execution_price":
            execution_price,

        "gross_value":
            gross_value,

        "commission":
            commission,

        "sec_fee":
            sec_fee,

        "finra_taf":
            finra_taf,

        "explicit_fees":
            explicit_fees,

        "slippage_bps":
            float(
                slippage_bps
            ),

        "slippage_cost":
            slippage_cost,

        "total_friction":
            total_friction,

        "cash_required":
            cash_required,

        "net_proceeds":
            net_proceeds,
    }