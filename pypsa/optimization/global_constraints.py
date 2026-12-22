# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Define global constraints for optimisation problems with Linopy."""

from typing import TYPE_CHECKING

from pypsa.optimization._removed import removed_names

if not TYPE_CHECKING:
    __getattr__ = removed_names(__name__)
