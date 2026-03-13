# SPDX-FileCopyrightText: 2026 Christopher Wright
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Test package.

This file is what makes ``from tests.conftest import ...`` work. Without it the
suite passes only when pytest is invoked from the repository root -- cwd lands
on ``sys.path`` and ``tests`` resolves as a namespace package by accident. Run
it from anywhere else, as CI does, and three modules fail to import.
"""
