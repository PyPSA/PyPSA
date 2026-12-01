<!--
SPDX-FileCopyrightText: PyPSA Contributors

SPDX-License-Identifier: CC-BY-4.0
-->

::: pypsa.components.Components
    options:
        heading_level: 2
        members_order: source
        inherited_members: true
        filters:
        - "!^_[^_]"
        - "!logger"
        - "!iteration"
        - "!__deepcopy__"
        - "!__getitem__"
        - "!__setitem__"
        - "!add"
        - "!get_bounds_pu"

::: pypsa.components.components.ComponentsData
    options:
        heading_level: 2

::: pypsa.components.Multiport
    options:
        heading_level: 2
        members:
        - unsuffixed_attrs
        - additional_ports

::: pypsa.components.COMPONENT_CLASSES
    options:
        heading_level: 2
