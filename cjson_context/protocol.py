"""CJSON 5.3 protocol identity; session negotiation is out-of-band to frames."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

PROTOCOL_NAME = "CJSON"
PROTOCOL_VERSION = "5.3.0"
DELTA_FORMAT = "tree_v1"
# Schema 3: frames carry a session tag (and an optional HMAC). 5.2 peers
# (schema 2) are rejected at negotiation instead of failing frame by frame.
SCHEMA_VERSION = 3


def _parse_version(v: str) -> tuple[int, int, int]:
    parts = v.split(".")
    if len(parts) != 3 or any(not p.isdigit() for p in parts):
        raise ValueError("Malformed protocol version")
    return int(parts[0]), int(parts[1]), int(parts[2])


@dataclass(frozen=True)
class ProtocolOffer:
    protocol: str = PROTOCOL_NAME
    version: str = PROTOCOL_VERSION
    delta_format: str = DELTA_FORMAT
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "version": self.version,
            "delta_format": self.delta_format,
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, value: object) -> ProtocolOffer:
        required = {"protocol", "version", "delta_format", "schema_version"}
        if not isinstance(value, dict) or set(value) != required:
            raise ValueError("Invalid CJSON protocol offer")
        if not all(isinstance(value[k], str) and value[k] for k in ("protocol", "version", "delta_format")):
            raise ValueError("Invalid protocol fields")
        sv = value["schema_version"]
        if isinstance(sv, bool) or not isinstance(sv, int) or sv < 1:
            raise ValueError("schema_version must be a positive integer")
        return cls(value["protocol"], value["version"], value["delta_format"], sv)


def negotiate(local: ProtocolOffer, remote: ProtocolOffer) -> ProtocolOffer:
    for offer in (local, remote):
        if not isinstance(offer.protocol, str) or not offer.protocol:
            raise ValueError("Invalid protocol name")
        if not isinstance(offer.version, str) or not offer.version:
            raise ValueError("Invalid protocol version")
        if not isinstance(offer.delta_format, str) or not offer.delta_format:
            raise ValueError("Invalid delta format")
        sv = offer.schema_version
        if isinstance(sv, bool) or not isinstance(sv, int) or sv < 1:
            raise ValueError("Invalid schema version")
    if local.protocol != PROTOCOL_NAME or remote.protocol != PROTOCOL_NAME:
        raise ValueError("Protocol name mismatch")
    lv, rv = _parse_version(local.version), _parse_version(remote.version)
    if lv[0] != rv[0] or local.delta_format != remote.delta_format or local.schema_version != remote.schema_version:
        raise ValueError("Incompatible CJSON peers")
    return local
