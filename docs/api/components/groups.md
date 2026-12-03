<!--
SPDX-FileCopyrightText: PyPSA Contributors

SPDX-License-Identifier: CC-BY-4.0
-->

Groups hold non-physical data, such as countries or bidding zones. A user group
is also a dimension of the optimisation problem: its columns are parameters,
its pointers are relations and the shadow prices of its constraints return to
it. See [Constraints over groups](../../user-guide/optimization/custom-constraints.md#constraints-over-groups)
for a worked example.

::: pypsa.components.groups.GroupsStore
    options:
        heading_level: 2
        members_order: source

::: pypsa.components.groups.Group
    options:
        heading_level: 2
        members_order: source
