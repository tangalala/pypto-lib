# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Hard requirement 3 of 3: a ``U``-graded constant cannot decide an optimality comparison.

A ``U`` constant is one nobody has measured. If it were allowed into a comparison,
the framework would be ranking plans by a number it invented. ``require_verified``
is the gate, and it is tested from both sides: it must refuse a ``U`` name, and it
must not refuse a ``V`` or ``I`` name, or it would be useless rather than strict.
"""

from __future__ import annotations

import pytest

from rsl.oracle import (
    SOURCE_GRADES,
    ConstantSet,
    ConstantSetError,
    UnknownConstant,
    UntrustedConstant,
    get_oracle,
    load_constants,
)
from rsl.oracle.constants import merge
from rsl.tests import fixtures


def test_every_constant_has_a_grade_and_a_source():
    """A number without provenance is indistinguishable from a guess."""
    constant_set = load_constants("cs-2026-12-21-a")
    for name in constant_set.names:
        constant = constant_set.constant(name)
        assert constant.src in SOURCE_GRADES
        assert constant.ref.strip(), f"{name} has no ref"


def test_require_verified_refuses_a_u_constant():
    """The gate itself, on a hand-built set so the test does not depend on which shipped constant is U."""
    constant_set = ConstantSet(
        {
            "id": "cs-test-u",
            "soc": "test",
            "values": {
                "known": {"v": 1.0, "src": "V", "ref": "measured"},
                "guessed": {"v": 2.0, "src": "U", "ref": "nobody measured this"},
            },
        }
    )
    with pytest.raises(UntrustedConstant, match="guessed"):
        constant_set.require_verified(["guessed"])
    # A verified name passes even when an untrusted one exists elsewhere in the set.
    constant_set.require_verified(["known"])


def test_require_verified_refuses_any_u_when_given_no_names():
    """With no argument it checks the whole set, so a caller cannot forget a constant."""
    constant_set = ConstantSet(
        {
            "id": "cs-test-u2",
            "soc": "test",
            "values": {
                "known": {"v": 1.0, "src": "V", "ref": "measured"},
                "guessed": {"v": 2.0, "src": "U", "ref": "nobody measured this"},
            },
        }
    )
    with pytest.raises(UntrustedConstant):
        constant_set.require_verified()


def test_require_verified_accepts_v_and_i():
    """``I`` is inferred, not unknown: it may inform a comparison, with the caveat recorded."""
    constant_set = load_constants("cs-2026-12-21-a")
    inferred = [n for n in constant_set.names if constant_set.source(n) == "I"]
    verified = [n for n in constant_set.names if constant_set.source(n) == "V"]
    assert inferred and verified
    constant_set.require_verified(verified)
    constant_set.require_verified(inferred)


def test_dispatch_is_graded_u_because_it_is_a_simulator_bound():
    """The one constant the whole framework leans on has never been measured on silicon."""
    constant_set = load_constants("cs-2026-12-21-a")
    assert constant_set.source("dispatch_us") == "U"
    assert "UPPER BOUND" in constant_set.ref("dispatch_us")
    with pytest.raises(UntrustedConstant, match="dispatch_us"):
        constant_set.require_verified(["dispatch_us"])


def test_the_untrusted_message_names_the_value_and_the_reason():
    """A refusal has to be actionable: which constant, what value, where it came from."""
    constant_set = load_constants("cs-2026-12-21-a")
    with pytest.raises(UntrustedConstant) as excinfo:
        constant_set.require_verified(["dispatch_us"])
    message = str(excinfo.value)
    assert "dispatch_us" in message
    assert "5.34" in message
    assert "a5sim" in message
    assert "new set id" in message


def test_untrusted_lists_only_u_names():
    constant_set = load_constants("cs-2026-12-21-a")
    untrusted = constant_set.untrusted()
    assert untrusted, "the shipped set should have at least one U constant"
    assert all(constant_set.source(n) == "U" for n in untrusted)
    assert "mac_per_cyc_aic" not in untrusted


def test_a_constant_set_with_only_v_and_i_passes_the_gate():
    """The gate is a property of the ruler, so a fully measured ruler must clear it."""
    verified_only = ConstantSet(
        {
            "id": "cs-test-verified",
            "soc": "test",
            "values": {
                "aic_count": {"v": 8, "src": "V", "ref": "ini"},
                "freq_ghz": {"v": 1.4, "src": "I", "ref": "user"},
            },
        }
    )
    verified_only.require_verified()


def test_merge_can_clear_a_u_grade_by_supplying_a_measured_value():
    """The intended path out: measure it, publish a new set id, and the gate opens."""
    base = load_constants("cs-2026-12-21-a")
    with pytest.raises(UntrustedConstant):
        base.require_verified(["dispatch_us"])
    measured = merge(
        base,
        {"dispatch_us": {"v": 2.1, "src": "V", "ref": "PMU trace on davinci-v3510, 400 tasks"}},
        new_id="cs-test-dispatch-measured",
    )
    measured.require_verified(["dispatch_us"])
    assert measured.source("dispatch_us") == "V"
    # The old ruler is untouched, so records taken with it keep meaning what they meant.
    assert base.source("dispatch_us") == "U"


def test_a_bad_grade_is_refused_at_load():
    """Only V/I/U exist; a typo must not silently become a grade."""
    with pytest.raises(ConstantSetError, match="source grade"):
        ConstantSet(
            {
                "id": "cs-test-bad",
                "soc": "test",
                "values": {"x": {"v": 1.0, "src": "VERIFIED", "ref": "typo"}},
            }
        )


def test_a_constant_without_a_ref_is_refused():
    with pytest.raises(ConstantSetError, match="ref"):
        ConstantSet(
            {"id": "cs-test-noref", "soc": "test", "values": {"x": {"v": 1.0, "src": "V", "ref": ""}}}
        )


def test_an_extra_field_in_a_constant_is_refused():
    """The shape is exactly {v, src, ref}; an extra key could hide an unrecorded caveat."""
    with pytest.raises(ConstantSetError, match="exactly"):
        ConstantSet(
            {
                "id": "cs-test-extra",
                "soc": "test",
                "values": {"x": {"v": 1.0, "src": "V", "ref": "r", "note": "surprise"}},
            }
        )


def test_unknown_constant_raises_rather_than_defaulting():
    """A missing constant must not fall back to a plausible number."""
    constant_set = load_constants("cs-2026-12-21-a")
    with pytest.raises(UnknownConstant, match="does not define"):
        constant_set.get("not_a_constant")


def test_records_depending_on_u_carry_the_warning(constants, traffic_gir):
    """Grading dispatch U must surface in every record whose numbers use it."""
    from rsl.oracle import Plan

    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    record = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    assert "dispatch_unverified" in record.warnings
    # The ceiling is derived from dispatch, so it is flagged with the same caveat.
    assert record.util_ceiling > 0


def test_a_verified_dispatch_set_drops_the_warning(constants, traffic_gir):
    """Once dispatch is measured the caveat must disappear, or it becomes noise nobody reads."""
    from rsl.oracle import Plan

    measured = merge(
        constants,
        {"dispatch_us": {"v": 2.1, "src": "V", "ref": "PMU trace, 400 tasks"}},
        new_id="cs-test-dispatch-v",
    )
    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    record = get_oracle("analytic-v1", measured).measure_graph(plan, gir=traffic_gir)
    assert "dispatch_unverified" not in record.warnings
    # The wave tax is still unverified on every backend, so that warning stays.
    assert "wave_tax_unverified" in record.warnings
