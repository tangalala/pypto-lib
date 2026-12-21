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

    def __init__(self, data: dict, *, path: Path | None = None) -> None:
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

    def require_verified(self, names: list[str] | None = None) -> None:
        """Raise ``UntrustedConstant`` if any requested constant is graded ``U``.

        With no argument, checks every constant in the set. This is the gate that
        keeps an unknown number from silently deciding "which plan is faster".
        """
        bad = self.untrusted(names)
        if bad:
            detail = "; ".join(f"{n} = {self.get(n)!r} (ref: {self.ref(n)})" for n in bad)
            raise UntrustedConstant(
                f"constant set {self.id} grades these constants 'U' (unknown) and they cannot take part "
                f"in an optimality comparison: {detail}. Measure them, then publish a new set id."
            )

    def fingerprint(self) -> str:
        """Content hash of the set, so a record can be tied to the exact numbers used."""
        payload = {
            "id": self.id,
            "soc": self.soc,
            "values": {n: c.to_dict() for n, c in sorted(self._values.items())},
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


def load(constant_set_id: str, *, directory: str | Path | None = None) -> ConstantSet:
    """Load a constant set by id from ``rsl/constants/<id>.json``."""
    paths = [Path(directory) / f"{_normalise_id(constant_set_id)}.json"] if directory else _candidate_paths(
        constant_set_id
    )
    for path in paths:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ConstantSetError(f"{path} is not valid JSON: {exc}") from exc
            constant_set = ConstantSet(data, path=path)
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
        }
    )
