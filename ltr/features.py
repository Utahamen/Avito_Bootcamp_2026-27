"""The original candidate-level feature order."""

from .data import SCHEMA

BASE = [c for c in SCHEMA if c not in {"day", "search_id", "item_id", "query", "title"}]
