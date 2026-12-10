"""Draft report narrative for an early ring, built only from the ring's own facts."""

from datetime import UTC, datetime

MAX_ACCOUNTS = 10


def _utc(ts: int) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d %H:%M UTC")


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def draft_narrative(*, ring: dict, accounts: list[dict], reasons: list[dict],
                    matched_pattern: dict | None, unrated_transfers: int) -> str:
    """`accounts` must already be ordered by how many transfers each took part in."""
    paragraphs = [
        f"Early ring {ring['ring_id']} groups {_count(ring['n_edges'], 'alerted transfer')} between "
        f"{_count(ring['n_accounts'], 'account')}. The first early alert was raised at "
        f"{_utc(ring['first_alert_ts'])} and the latest alerted transfer was made at {_utc(ring['last_ts'])}.",
    ]
    total = f"The transfers moved {ring['usd']:,.2f} USD-equivalent in total."
    if unrated_transfers:
        total += f" Transfers in currencies with no USD rate are not counted ({unrated_transfers})."
    paragraphs.append(total)
    if reasons:
        paragraphs.append("The alerts were driven mainly by: " + "; ".join(r["label"] for r in reasons) + ".")
    if matched_pattern is not None:
        overlap = matched_pattern["overlap"]
        paragraphs.append(
            f"The group overlaps known {matched_pattern['type']} pattern {matched_pattern['id']}"
            + ("." if overlap is None else f" (overlap {overlap:.0%}).")
        )
    else:
        paragraphs.append("The group does not match a known laundering pattern.")
    shown = accounts[:MAX_ACCOUNTS]
    heading = "Accounts by number of transfers" if len(shown) == len(accounts) else (
        f"The {len(shown)} accounts with the most transfers, of {len(accounts)}"
    )
    paragraphs.append("\n".join([f"{heading}:", *(
        f"- {a['acct_key']}: sent {a['sent']}, received {a['received']}" for a in shown
    )]))
    paragraphs.append("This is a machine-generated draft. An analyst must review it before filing.")
    return "\n\n".join(paragraphs)
