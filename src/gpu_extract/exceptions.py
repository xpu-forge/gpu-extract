# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Exceptions raised while cracking a container open."""

from __future__ import annotations

__all__ = ["ExtractError", "UnsupportedFormatError"]


class ExtractError(Exception):
    """A container could not be read, or was not what it claimed to be."""


class UnsupportedFormatError(ExtractError):
    """The input is a recognised container this package cannot yet unpack."""
