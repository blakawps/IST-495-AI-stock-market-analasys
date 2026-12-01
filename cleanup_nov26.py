from datetime import datetime, date, time, timezone
from zoneinfo import ZoneInfo

from db import db


EASTERN = ZoneInfo("America/New_York")

TARGET_DATE = date(
    2026,
    11,
    26,
)

AGENT_ID = "paper_agent"


# =========================================================
# BUILD EXACT EASTERN-DAY UTC RANGE
# =========================================================

start_et = datetime.combine(
    TARGET_DATE,
    time.min,
    tzinfo=EASTERN,
)

end_et = datetime.combine(
    TARGET_DATE,
    time.max,
    tzinfo=EASTERN,
)

start_utc = start_et.astimezone(
    timezone.utc
)

end_utc = end_et.astimezone(
    timezone.utc
)


print()
print("DELETE RANGE")
print("============")
print("Eastern:", start_et, "->", end_et)
print("UTC:    ", start_utc, "->", end_utc)
print()


# =========================================================
# COLLECTIONS
# =========================================================

agent_state = db["agent_state"]
agent_positions = db["agent_positions"]
agent_trades = db["agent_trades"]
agent_decisions = db["agent_decisions"]

rl_market_history = db["rl_market_history"]
rl_pending_actions = db["rl_pending_actions"]
rl_experiences = db["rl_experiences"]
rl_trade_reviews = db["rl_trade_reviews"]
rl_predictions = db["rl_predictions"]


date_filter = {
    "$gte": start_utc,
    "$lte": end_utc,
}


# =========================================================
# GET START-OF-DAY PAPER ACCOUNT VALUE
# BEFORE CHANGING ANYTHING
# =========================================================

state = (
    agent_state.find_one(
        {"_id": AGENT_ID}
    )
    or {}
)

day_start_value = float(
    state.get(
        "day_start_value",
        state.get(
            "cash",
            100000.0,
        ),
    )
)

print(
    "Restoring paper account to:",
    f"${day_start_value:,.2f}",
)
print()


# =========================================================
# DELETE TODAY'S PAPER TRADES
# =========================================================

result = agent_trades.delete_many(
    {
        "timestamp":
            date_filter
    }
)

print(
    "agent_trades deleted:",
    result.deleted_count,
)


# =========================================================
# DELETE POSITIONS OPENED TODAY
#
# Intraday agent should have had no overnight positions.
# This removes the fake holiday positions.
# =========================================================

result = agent_positions.delete_many(
    {
        "opened_at":
            date_filter
    }
)

print(
    "agent_positions deleted:",
    result.deleted_count,
)


# =========================================================
# DELETE TODAY'S RL MARKET OBSERVATIONS
# =========================================================

result = rl_market_history.delete_many(
    {
        "timestamp":
            date_filter
    }
)

print(
    "rl_market_history deleted:",
    result.deleted_count,
)


# =========================================================
# DELETE TODAY'S RL PREDICTIONS
# =========================================================

result = rl_predictions.delete_many(
    {
        "timestamp":
            date_filter
    }
)

print(
    "rl_predictions deleted:",
    result.deleted_count,
)


# =========================================================
# DELETE TODAY'S PENDING ACTIONS
# =========================================================

result = rl_pending_actions.delete_many(
    {
        "timestamp":
            date_filter
    }
)

print(
    "rl_pending_actions deleted:",
    result.deleted_count,
)


# =========================================================
# DELETE RL EXPERIENCES CREATED TODAY
# =========================================================

result = rl_experiences.delete_many(
    {
        "created_at":
            date_filter
    }
)

print(
    "rl_experiences deleted:",
    result.deleted_count,
)


# =========================================================
# DELETE TRADE REVIEWS CREATED TODAY
# =========================================================

result = rl_trade_reviews.delete_many(
    {
        "created_at":
            date_filter
    }
)

print(
    "rl_trade_reviews deleted:",
    result.deleted_count,
)


# =========================================================
# DELETE TODAY'S LATEST DECISION RECORDS
#
# agent_decisions stores latest observations per symbol.
# =========================================================

result = agent_decisions.delete_many(
    {
        "$or": [
            {
                "timestamp":
                    date_filter
            },
            {
                "updated_at":
                    date_filter
            },
        ]
    }
)

print(
    "agent_decisions deleted:",
    result.deleted_count,
)


# =========================================================
# RESTORE PAPER PORTFOLIO TO START OF DAY
# =========================================================

now = datetime.now(
    timezone.utc
)

agent_state.update_one(
    {
        "_id":
            AGENT_ID
    },
    {
        "$set": {
            "cash":
                day_start_value,

            "day_start_value":
                day_start_value,

            "session_date":
                TARGET_DATE.isoformat(),

            "enabled":
                False,

            "last_run":
                None,

            "last_status":
                (
                    "Nov 26, 2026 holiday "
                    "paper-trading data removed"
                ),

            "updated_at":
                now,
        }
    },
)


print()
print(
    "Paper cash restored:",
    f"${day_start_value:,.2f}",
)

print()
print(
    "NOVEMBER 26 CLEANUP COMPLETE"
)