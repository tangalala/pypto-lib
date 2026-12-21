# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Explicit acceptance of unverified constants: the whitelist, and its trail.

A ``U`` constant must never be dropped silently. It may be used, but only by naming
it, and then every record says so. The whitelist is part of the ruler, so two records
measured under different whitelists are not comparable -- the same rule as two
different constant sets, for the same reason.
"""

from __future__ import annotations

import pytest

from rsl.oracle import (
    ConstantSet,
    ConstantSetError,
    CrossConstantSetComparison,
    Plan,
    UnknownConstant,
    UntrustedConstant,
    UnverifiedAssumptionMismatch,
    compare,
    get_oracle,
    gir_view,
    load_constants,
)
from rsl.tests import fixtures

DISPATCH = "dispatch_us"
P90 = "dispatch_p90_us"


def _plan(gir):
    return Plan.from_dict(fixtures.per_op_plan(gir))


def _gir_id(gir):
    return gir_view(gir).gir_id()


# --------------------------------------------------------------------------
# require_verified: outside the whitelist still raises
# --------------------------------------------------------------------------


def test_a_u_constant_outside_the_whitelist_still_raises(constants):
    """The whitelist does not weaken the gate for anything it does not name.

    Both constants are requested and only one is accepted, so the other must still
    raise -- that is the whole point of naming them individually.
    """
    assert constants.source(DISPATCH) == "U"
    assert constants.source(P90) == "U"
    with pytest.raises(UntrustedConstant, match=DISPATCH):
        constants.require_verified([DISPATCH, P90], accept_unverified={P90})


def test_a_whitelist_entry_for_a_constant_not_requested_is_refused(constants):
    """Accepting something that never took part would put it in the provenance falsely."""
    with pytest.raises(ConstantSetError, match="were not part of this check"):
        constants.require_verified([DISPATCH], accept_unverified={P90})


def test_a_u_constant_in_the_whitelist_passes(constants):
    constants.require_verified([DISPATCH], accept_unverified={DISPATCH})


def test_an_unrequested_whitelist_entry_is_refused(constants):
    """Accepting a name that never took part would put it in the provenance falsely."""
    with pytest.raises(ConstantSetError, match="were not part of this check"):
        constants.require_verified(["mac_per_cyc_aic"], accept_unverified={DISPATCH})


def test_a_whitelisted_name_the_set_does_not_define_is_refused():
    with pytest.raises(UnknownConstant, match="does not define"):
        ConstantSet(
            {"id": "cs-x", "soc": "t", "values": {"a": {"v": 1, "src": "V", "ref": "r"}}},
            accept_unverified={"not_a_constant"},
        )


def test_accepting_a_verified_constant_is_a_no_op_not_an_assertion(constants):
    """A ``V`` name in the whitelist must not appear in the record's provenance."""
    assert constants.source("mac_per_cyc_aic") == "V"
    accepted = constants.with_unverified_accepted({"mac_per_cyc_aic"})
    assert accepted.accepted_unverified == frozenset()
    # And the fingerprint is unchanged, so it is the same ruler.
    assert accepted.fingerprint() == constants.fingerprint()


def test_the_shipped_set_records_only_u_names_as_accepted(constants):
    accepted = constants.with_unverified_accepted({DISPATCH, P90, "mac_per_cyc_aic"})
    assert accepted.accepted_unverified == frozenset({DISPATCH, P90})


def test_whitelist_is_immutable(constants):
    """Two whitelists must never be confused for one another."""
    a = constants.with_unverified_accepted({DISPATCH})
    b = constants.with_unverified_accepted({DISPATCH, P90})
    assert a.accepted_unverified == frozenset({DISPATCH})
    assert b.accepted_unverified == frozenset({DISPATCH, P90})
    assert constants.accepted_unverified == frozenset()


def test_the_whitelist_changes_the_fingerprint(constants):
    """A whitelist is part of the ruler, so it must be part of the ruler's identity."""
    plain = constants
    one = constants.with_unverified_accepted({DISPATCH})
    two = constants.with_unverified_accepted({DISPATCH, P90})
    assert len({plain.fingerprint(), one.fingerprint(), two.fingerprint()}) == 3


def test_merge_carries_the_whitelist_forward(constants):
    """Dropping it would silently upgrade a measurement's stated assumptions."""
    from rsl.oracle.constants import merge

    accepted = constants.with_unverified_accepted({DISPATCH})
    derived = merge(accepted, {"task_overhead_us": 0.5}, new_id="cs-test-merge-wl")
    assert derived.accepted_unverified == frozenset({DISPATCH})


# --------------------------------------------------------------------------
# Records carry the whitelist
# --------------------------------------------------------------------------


def test_a_record_measured_with_a_whitelist_says_so(constants, traffic_gir):
    accepted = constants.with_unverified_accepted({DISPATCH})
    record = get_oracle("analytic-v1", accepted).measure_graph(_plan(traffic_gir), gir=traffic_gir)
    assert record.accepted_unverified == [DISPATCH]
    # Visible in the serialised payload, so --json output carries it.
    assert record.payload()["accepted_unverified"] == [DISPATCH]


def test_a_record_with_no_whitelist_carries_an_empty_list_not_a_missing_key(constants, traffic_gir):
    """A reader must be able to tell "none accepted" from "field omitted"."""
    record = get_oracle("analytic-v1", constants).measure_graph(_plan(traffic_gir), gir=traffic_gir)
    assert record.accepted_unverified == []
    assert "accepted_unverified" in record.payload()


def test_region_records_carry_the_whitelist_too(constants, traffic_gir):
    accepted = constants.with_unverified_accepted({DISPATCH})
    oracle = get_oracle("analytic-v1", accepted)
    graph = oracle.measure_graph(_plan(traffic_gir), gir=traffic_gir)
    for entry in graph.per_region:
        assert entry["accepted_unverified"] == [DISPATCH]
    alone = oracle.measure(_plan(traffic_gir), region_id="r0", gir=traffic_gir)
    assert alone.accepted_unverified == [DISPATCH]


def test_the_whitelist_is_sorted_in_the_record(constants, traffic_gir):
    """Sorted so two records with the same set have byte-identical payloads."""
    accepted = constants.with_unverified_accepted({P90, DISPATCH})
    record = get_oracle("analytic-v1", accepted).measure_graph(_plan(traffic_gir), gir=traffic_gir)
    assert record.accepted_unverified == sorted([DISPATCH, P90])


# --------------------------------------------------------------------------
# record_id must change with the whitelist
# --------------------------------------------------------------------------


def test_the_whitelist_changes_the_record_id(constants, traffic_gir):
    """The same plan under two whitelists must not share an id: it means something else."""
    plan = _plan(traffic_gir)
    one = get_oracle("analytic-v1", constants.with_unverified_accepted({DISPATCH})).measure_graph(
        plan, gir=traffic_gir
    )
    two = get_oracle(
        "analytic-v1", constants.with_unverified_accepted({DISPATCH, P90})
    ).measure_graph(plan, gir=traffic_gir)
    assert one.accepted_unverified != two.accepted_unverified
    assert one.record_id != two.record_id
    # The latency is identical: only the stated assumptions differ, which is exactly
    # why the id has to change.
    assert one.latency_us == two.latency_us


def test_the_same_whitelist_gives_the_same_record_id(constants, traffic_gir):
    """Set order must not matter, or the same assumptions would produce two ids."""
    plan = _plan(traffic_gir)
    a = get_oracle("analytic-v1", constants.with_unverified_accepted([DISPATCH, P90])).measure_graph(
        plan, gir=traffic_gir
    )
    b = get_oracle("analytic-v1", constants.with_unverified_accepted([P90, DISPATCH])).measure_graph(
        plan, gir=traffic_gir
    )
    assert a.record_id == b.record_id


def test_a_stored_whitelist_survives_the_round_trip(store, constants, traffic_gir):
    accepted = constants.with_unverified_accepted({DISPATCH})
    record = get_oracle("analytic-v1", accepted).measure_graph(_plan(traffic_gir), gir=traffic_gir)
    store.append(record)
    stored = store.get(record.record_id)
    assert stored.accepted_unverified == [DISPATCH]
    assert stored.record_id == record.record_id


# --------------------------------------------------------------------------
# compare / best / rank refuse mixed whitelists
# --------------------------------------------------------------------------


def test_compare_refuses_records_with_different_whitelists(constants, traffic_gir):
    plan = _plan(traffic_gir)
    a = get_oracle("analytic-v1", constants.with_unverified_accepted({DISPATCH})).measure_graph(
        plan, gir=traffic_gir
    )
    b = get_oracle(
        "analytic-v1", constants.with_unverified_accepted({DISPATCH, P90})
    ).measure_graph(plan, gir=traffic_gir)
    with pytest.raises(UnverifiedAssumptionMismatch, match="different unverified constants"):
        compare(a, b)
    with pytest.raises(UnverifiedAssumptionMismatch):
        compare(b, a)


def test_compare_refuses_whitelisted_against_unwhitelisted(constants, traffic_gir):
    """An empty whitelist is a whitelist: it means "nothing unverified was accepted"."""
    plan = _plan(traffic_gir)
    plain = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    accepted = get_oracle(
        "analytic-v1", constants.with_unverified_accepted({DISPATCH})
    ).measure_graph(plan, gir=traffic_gir)
    with pytest.raises(UnverifiedAssumptionMismatch):
        compare(plain, accepted)


def test_compare_accepts_two_records_with_the_same_whitelist(constants, traffic_gir):
    accepted = constants.with_unverified_accepted({DISPATCH})
    oracle = get_oracle("analytic-v1", accepted)
    a = oracle.measure_graph(_plan(traffic_gir), gir=traffic_gir)
    b = oracle.measure_graph(
        Plan.from_dict(fixtures.linear_plan(traffic_gir, [4] + [1] * 17)), gir=traffic_gir
    )
    result = compare(a, b)
    assert result["accepted_unverified"] == [DISPATCH]
    # The claim names the accepted assumption, so it cannot be quoted without it.
    assert DISPATCH in result["claim"]
    assert "model result" in result["claim"]


def test_best_can_be_narrowed_to_one_whitelist(store, constants, traffic_gir):
    """``best`` must be able to answer "fastest under exactly these assumptions"."""
    plan = _plan(traffic_gir)
    plain = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    accepted = get_oracle(
        "analytic-v1", constants.with_unverified_accepted({DISPATCH})
    ).measure_graph(plan, gir=traffic_gir)
    store.append(plain)
    store.append(accepted)

    gir_id = _gir_id(traffic_gir)
    only_plain = store.best(
        gir_id, backend="analytic-v1", constant_set_id=constants.id, accepted_unverified=[]
    )
    only_accepted = store.best(
        gir_id, backend="analytic-v1", constant_set_id=constants.id, accepted_unverified=[DISPATCH]
    )
    assert only_plain.record_id == plain.record_id
    assert only_accepted.record_id == accepted.record_id
    # Unfiltered returns something, and it names its own whitelist.
    any_record = store.best(gir_id, backend="analytic-v1", constant_set_id=constants.id)
    assert any_record is not None
    assert any_record.accepted_unverified in ([], [DISPATCH])


def test_rank_filters_by_whitelist(store, constants, traffic_gir):
    plan = _plan(traffic_gir)
    for accepted in ((), (DISPATCH,), (DISPATCH, P90)):
        oracle = get_oracle("analytic-v1", constants.with_unverified_accepted(accepted))
        store.append(oracle.measure_graph(plan, gir=traffic_gir))
    gir_id = _gir_id(traffic_gir)
    everything = store.rank(gir_id, backend="analytic-v1", constant_set_id=constants.id)
    assert len(everything) == 3
    narrowed = store.rank(
        gir_id, backend="analytic-v1", constant_set_id=constants.id, accepted_unverified=[DISPATCH]
    )
    assert len(narrowed) == 1
    assert narrowed[0].accepted_unverified == [DISPATCH]


def test_best_returns_none_when_no_record_matches_the_whitelist(store, constants, traffic_gir):
    plan = _plan(traffic_gir)
    store.append(get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir))
    assert (
        store.best(
            _gir_id(traffic_gir),
            backend="analytic-v1",
            constant_set_id=constants.id,
            accepted_unverified=[P90],
        )
        is None
    )


def test_the_two_refusals_are_distinguishable(constants, traffic_gir):
    """Different rulers and different whitelists are different failures."""
    from rsl.oracle.constants import merge

    plan = _plan(traffic_gir)
    a = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    other_set = merge(constants, {"task_overhead_us": 0.4}, new_id="cs-test-other-set")
    b = get_oracle("analytic-v1", other_set).measure_graph(plan, gir=traffic_gir)
    with pytest.raises(CrossConstantSetComparison):
        compare(a, b)

    c = get_oracle(
        "analytic-v1", constants.with_unverified_accepted({DISPATCH})
    ).measure_graph(plan, gir=traffic_gir)
    with pytest.raises(UnverifiedAssumptionMismatch):
        compare(a, c)
    # Both are StoreErrors, so a caller can catch the family or the specific case.
    from rsl.oracle import StoreError

    assert issubclass(UnverifiedAssumptionMismatch, StoreError)
    assert issubclass(CrossConstantSetComparison, StoreError)


# --------------------------------------------------------------------------
# The search-layer usage the whitelist exists for
# --------------------------------------------------------------------------


def test_the_intended_search_layer_call():
    """One explicit declaration, then every record carries the fact.

    The whole set is checked, so every ``U`` constant must be named -- accepting only
    ``dispatch_us`` leaves ``dispatch_p90_us`` and the silicon placeholder unaccepted,
    which is correct: the caller has not agreed to those.
    """
    accepted = load_constants("cs-2026-12-21-a", accept_unverified={DISPATCH})
    # The set's own whitelist is the default, so the declaration is made once.
    accepted.require_verified(accepted.names, accept_unverified=accepted.untrusted())
    assert accepted.accepted_unverified == frozenset({DISPATCH})
    # But the *record* only claims what the caller declared, not what it had to
    # accept to get through a whole-set check.
    assert "dispatch_p90_us" not in accepted.accepted_unverified


def test_a_full_set_check_without_the_whitelist_still_fails(constants):
    """The path that used to be a footgun: an unqualified whole-set check."""
    with pytest.raises(UntrustedConstant):
        constants.require_verified(constants.names)
