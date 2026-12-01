"""Distinct id and money types, so a player id cannot pass for a team id."""

from __future__ import annotations

from typing import NewType

PlayerId = NewType("PlayerId", int)  # FPL element id; changes every season
PlayerCode = NewType("PlayerCode", int)  # FPL element code (Opta id); never changes
EntryId = NewType("EntryId", int)  # a manager's FPL team: the id in its URL
Price = NewType("Price", int)  # tenths of £m: 55 is £5.5m
