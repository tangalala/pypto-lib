# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Constant sets: the ruler every measurement is expressed in.

Answers: which hardware numbers a backend may use, where each number came from,
and whether it is trustworthy enough to decide a comparison. Does not answer:
what a good value would be (that is a measurement job), nor how a backend uses
a constant (each backend reads what it needs by name).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

SOURCE_GRADES = ("V", "I", "U")

# Search order for the shipped constant-set directory: an explicit override, then
# the repo layout (`rsl/constants/`), then a copy installed next to this package.
_ENV_DIR = "RSL_CONSTANTS_DIR"


class ConstantSetError(Exception):
    """Base class for constant-set problems."""


class UnknownConstant(ConstantSetError, KeyError):
    """A backend asked for a constant this set does not define."""

    def __str__(self) -> str:  # KeyError's repr quotes the message
        return str(self.args[0]) if self.args else ""


class UntrustedConstant(ConstantSetError):
    """A constant graded ``U`` was requested for a decision that requires ``V``/``I``."""


class ConstantSetNotFound(ConstantSetError):
    """No constant set with the requested id is on disk."""


@dataclass(frozen=True)
class Constant:
    value: float | int
    src: str
    ref: str

    def __post_init__(self) -> None:
        if self.src not in SOURCE_GRADES:
            raise ConstantSetError(f"constant source grade must be one of {SOURCE_GRADES}, got {self.src!r}")
        if not isinstance(self.ref, str) or not self.ref:
            raise ConstantSetError("every constant needs a non-empty 'ref' explaining where it came from")

    def to_dict(self) -> dict:
        return {"v": self.value, "src": self.src, "ref": self.ref}


def default_constants_dir() -> Path:
    override = os.environ.get(_ENV_DIR)
    if override:
        return Path(override)
    return Path(__file__).resolve().parent.parent / "constants"


def _normalise_id(constant_set_id: str) -> str:
    return constant_set_id[:-5] if constant_set_id.endswith(".json") else constant_set_id


class ConstantSet:
    """An immutable, hash-identified set of hardware constants.

    Two sets with different ids are different rulers: a latency measured under
    one is not comparable to a latency measured under the other, and the Oracle
    refuses to compare them (see ``store.best`` and ``store.compare``).
    """

    def __init__(
        self,
        data: dict,
        *,
        path: Path | None = None,
        accept_unverified: Iterable[str] = (),
    ) -> None:
        for key in ("id", "soc", "values"):
            if key not in data:
                raise ConstantSetError(f"constant set is missing required key {key!r}")
        if not isinstance(data["values"], dict) or not data["values"]:
            raise ConstantSetError("constant set has no values")
        self._data = data
        self.path = path
        self.id: str = str(data["id"])
        self.soc: str = str(data["soc"])
        self.version: str | None = data.get("oracle_contract_version")
        self.notes: str = str(data.get("notes", ""))
        self._values: dict[str, Constant] = {}
        for name, entry in data["values"].items():
            if not isinstance(entry, dict) or set(entry) != {"v", "src", "ref"}:
                raise ConstantSetError(
                    f"constant {name!r} must be exactly {{'v', 'src', 'ref'}}, got {entry!r}"
                )
            self._values[name] = Constant(value=entry["v"], src=entry["src"], ref=entry["ref"])
        # Constants the caller has explicitly agreed to use despite a 'U' grade.
        # Part of the ruler's identity: two records measured with different
        # whitelists were measured under different assumptions.
        accepted = frozenset(accept_unverified)
        unknown = sorted(n for n in accepted if n not in self._values)
        if unknown:
            raise UnknownConstant(
                f"accept_unverified names constants this set does not define: {unknown}; "
                f"it defines {sorted(self._values)}"
            )
        # Only names that are actually graded 'U' belong in the record; accepting a
        # verified constant is a no-op, not an assertion, and recording it would make
        # two identical rulers look different.
        self.accepted_unverified: frozenset[str] = frozenset(
            n for n in accepted if self._values[n].src == "U"
        )

    # -- access -----------------------------------------------------------

    def __contains__(self, name: object) -> bool:
        return name in self._values

    def __repr__(self) -> str:
        return f"ConstantSet(id={self.id!r}, soc={self.soc!r}, n={len(self._values)})"

    @property
    def names(self) -> list[str]:
        return sorted(self._values)

    def constant(self, name: str) -> Constant:
        try:
            return self._values[name]
        except KeyError:
            raise UnknownConstant(
                f"constant set {self.id} does not define {name!r}; it defines {sorted(self._values)}"
            ) from None

    def get(self, name: str) -> float | int:
        return self.constant(name).value

    def source(self, name: str) -> str:
        return self.constant(name).src

    def ref(self, name: str) -> str:
        return self.constant(name).ref

    def grade(self, name: str) -> str:
        return self.source(name)

    # -- trust ------------------------------------------------------------

    def untrusted(self, names: Iterable[str] | None = None) -> list[str]:
        """Names graded ``U``, optionally restricted to ``names``."""
        pool = self.names if names is None else list(names)
        return [n for n in pool if self.source(n) == "U"]

    def require_verified(
        self,
        names: list[str] | None = None,
        *,
        accept_unverified: Iterable[str] | None = None,
    ) -> None:
        """Raise ``UntrustedConstant`` if any requested constant is graded ``U`` and unaccepted.

        With no ``names``, checks every constant in the set.

        ``accept_unverified`` is the escape hatch, and it is deliberately explicit: a
        caller that needs an unmeasured constant says so once, by name, and every
        record it produces then carries that fact in ``accepted_unverified``. The
        alternative -- letting an unqualified call succeed -- would make the check
        something the search layer routes around rather than records, and an
        unverified constant would vanish into the numbers with nothing to show for it.

        Omitting the argument uses the whitelist this set was loaded with, so
        ``load_constants(id, accept_unverified={...})`` followed by
        ``require_verified(names)`` is the "declare once" form. Passing it explicitly
        *adds* to that whitelist for this check only; it never removes a name.
        """
        pool = self.names if names is None else list(names)
        extra = frozenset() if accept_unverified is None else frozenset(accept_unverified)
        accepted = frozenset(self.accepted_unverified) | extra
        stray = sorted(extra - set(pool))
        if stray:
            # Accepting a name that was never requested would put a constant in the
            # record's provenance that did not influence the measurement.
            raise ConstantSetError(
                f"accept_unverified names {stray} were not part of this check; "
                f"requested constants are {sorted(pool)}"
            )
        bad = [n for n in self.untrusted(pool) if n not in accepted]
        if bad:
            detail = "; ".join(f"{n} = {self.get(n)!r} (ref: {self.ref(n)})" for n in bad)
            allowed = sorted(accepted & set(bad))
            hint = (
                f" Accepted (unverified) already: {allowed}."
                if allowed
                else " Pass accept_unverified={...} to use one anyway; it will be recorded on every record."
            )
            raise UntrustedConstant(
                f"constant set {self.id} grades these constants 'U' (unknown) and they cannot take part "
                f"in an optimality comparison: {detail}.{hint} Measure them, then publish a new set id."
            )

    def with_unverified_accepted(self, names: Iterable[str]) -> ConstantSet:
        """This set, plus an explicit whitelist of unverified constants.

        Returns a new ``ConstantSet`` so ``accepted_unverified`` stays immutable and
        two whitelists cannot be confused for one another.
        """
        return ConstantSet(self._data, path=self.path, accept_unverified=set(self.accepted_unverified) | set(names))

    def fingerprint(self) -> str:
        """Content hash of the set, so a record can be tied to the exact numbers used.

        Includes ``accepted_unverified``: a whitelist changes what a number means, so
        two otherwise identical rulers with different whitelists are different rulers.
        """
        payload = {
            "id": self.id,
            "soc": self.soc,
            "values": {n: c.to_dict() for n, c in sorted(self._values.items())},
            "accepted_unverified": sorted(self.accepted_unverified),
        }
        from .contract import digest

        return digest(payload)

    def to_dict(self) -> dict:
        return dict(self._data)

    def derived(self, name: str, value: float | int, *, src: str, ref: str) -> Constant:
        """A constant computed from this set (e.g. bytes/cycle from GB/s and GHz).

        Returned, not registered: derived numbers are not part of the set's identity,
        so adding one cannot silently change what a stored record means.
        """
        return Constant(value=value, src=src, ref=ref)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def _candidate_paths(constant_set_id: str) -> list[Path]:
    stem = _normalise_id(constant_set_id)
    root = default_constants_dir()
    return [root / f"{stem}.json"]


def load(
    constant_set_id: str,
    *,
    directory: str | Path | None = None,
    accept_unverified: Iterable[str] = (),
) -> ConstantSet:
    """Load a constant set by id from ``rsl/constants/<id>.json``.

    ``accept_unverified`` names constants the caller will use despite a ``U`` grade.
    Passing it here, once, is how a search run declares "I am measuring under these
    unverified assumptions" -- and every record it produces then says so.
    """
    paths = [Path(directory) / f"{_normalise_id(constant_set_id)}.json"] if directory else _candidate_paths(
        constant_set_id
    )
    for path in paths:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ConstantSetError(f"{path} is not valid JSON: {exc}") from exc
            constant_set = ConstantSet(data, path=path, accept_unverified=accept_unverified)
            if constant_set.id != _normalise_id(constant_set_id):
                raise ConstantSetError(
                    f"{path} declares id {constant_set.id!r} but was requested as {constant_set_id!r}; "
                    "the file name and the id must agree, or a record could be attributed to the wrong ruler"
                )
            if constant_set.version not in (None, "orc-1"):
                raise ConstantSetError(
                    f"{path} targets oracle contract {constant_set.version!r}; this build speaks 'orc-1'"
                )
            return constant_set
    raise ConstantSetNotFound(
        f"no constant set {constant_set_id!r}; looked in {[str(p) for p in paths]}"
    )


def available(directory: str | Path | None = None) -> list[str]:
    """Ids of every constant set on disk, sorted."""
    root = Path(directory) if directory else default_constants_dir()
    if not root.is_dir():
        return []
    return sorted(p.stem for p in root.glob("*.json"))


def from_dict(data: dict) -> ConstantSet:
    return ConstantSet(data)


def merge(base: ConstantSet, overrides: dict[str, Any], *, new_id: str, notes: str = "") -> ConstantSet:
    """Build a new set from an existing one plus overrides.

    The id must change: a set is a ruler, and editing a ruler in place would make
    every record already taken with it mean something else.
    """
    if new_id == base.id:
        raise ConstantSetError(
            f"refusing to produce a modified constant set that keeps id {new_id!r}; "
            "any change to a constant requires a new id"
        )
    values = {n: c.to_dict() for n, c in base._values.items()}
    for name, spec in overrides.items():
        if isinstance(spec, Constant):
            values[name] = spec.to_dict()
        elif isinstance(spec, dict):
            values[name] = {
                "v": spec["v"],
                "src": spec.get("src", "U"),
                "ref": spec.get("ref", "override"),
            }
        else:
            values[name] = {"v": spec, "src": "U", "ref": "override"}
    return ConstantSet(
        {
            "id": new_id,
            "soc": base.soc,
            "oracle_contract_version": base.version or "orc-1",
            "notes": notes or f"derived from {base.id}",
            "values": values,
        },
        # The whitelist travels with the derived set: it is part of the ruler, and
        # dropping it would silently upgrade a measurement's stated assumptions.
        accept_unverified=base.accepted_unverified,
    )
