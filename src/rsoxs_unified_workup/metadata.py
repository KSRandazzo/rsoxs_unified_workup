"""Explicit post-export presentation updates; no calculations or original-file edits.

Preview reads today's configuration. Publication rechecks the export, sources,
and revision chain, then appends one complete audit record atomically.
"""
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import uuid

from rsoxs_unified_workup.catalog import (
    METADATA_SAMPLE_FIELDS, METADATA_NUMBER_FIELDS, _text,
    _metadata_changes, _validate_metadata_snapshot, read_export_metadata,
)
from rsoxs_unified_workup.review import _checked_export


def _sample_value(key, value):
    if key in METADATA_NUMBER_FIELDS:
        if value is None or _text(value).casefold() in {"", "n/a", "na", "nan", "none", "null"}:
            return None
        if isinstance(value, bool):
            raise ValueError(f"{key} must be a positive finite number or missing")
        return float(value)
    return _text(value) or None


def _source_fingerprints(config_dir, scan_set_id):
    from rsoxs_unified_workup.config import TABLE_FILES
    paths = {name: config_dir / filename for name, filename in TABLE_FILES.items()
             if (config_dir / filename).is_file()}
    paths["processing"] = config_dir / "processing" / f"{scan_set_id}.toml"
    return {name: {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for name, path in paths.items()}


def preview_metadata_update(export_directory, *, config_dir=None):
    """Preview allowed changes for ONE saved version, without writing anything.

    Source numerical/plotting parameters are not copied. A current run/polarization
    or sample identity mismatch is rejected, even if only warnings would change.
    """
    from rsoxs_unified_workup import config
    directory, original, digest = _checked_export(export_directory)
    saved = read_export_metadata(directory / "manifest.json")
    if saved["manifest_sha256"] != digest:
        raise ValueError("Export manifest changed while starting preview; preview again")
    config_dir = Path(config_dir or config.DEFAULT_CONFIG_DIR).resolve()
    scan_set_id = original["scan_set_id"]
    if Path(scan_set_id).name != scan_set_id or scan_set_id in {".", ".."}:
        raise ValueError("Unsafe scan-set identity")
    sources = _source_fingerprints(config_dir, scan_set_id)
    current = config.load_scan_set(scan_set_id, config_dir=config_dir)
    if _source_fingerprints(config_dir, scan_set_id) != sources:
        raise ValueError("Configuration files changed during preview; run preview again")
    if current["sample"]["sample_id"] != original["configuration"]["sample"]["sample_id"]:
        raise ValueError("Current CSV sample identity differs from this saved export")
    actual = config.configured_scan_records(current)
    expected = config.configured_scan_records(original["configuration"])
    if actual != expected:
        raise ValueError("Current run/polarization identities differ from this saved export; do not reassign warnings")
    effective = saved["effective_manifest"]
    sample = {key: _sample_value(key, current["sample"][key]) if key in current["sample"]
              else effective["configuration"]["sample"].get(key) for key in METADATA_SAMPLE_FIELDS}
    annotations = config.get_workup_metadata(current)
    # Preserve a historical export label without consulting today's TOML status.
    # A warning/descriptor update must never revise draft/final bookkeeping.
    old_annotations = effective.get("workup_metadata")
    if old_annotations is not None:
        for key in ("workup_status", "status_recorded"):
            annotations[key] = old_annotations[key]
    snapshot = {"sample": sample, "workup_metadata": annotations}
    proposed = _validate_metadata_snapshot(original, snapshot)
    changes = _metadata_changes(effective, proposed, include_status=False)
    # Informational only: never copy these settings, even if the source was edited.
    def parameters(configuration):
        processing = dict(configuration.get("processing", {}))
        processing.pop("workup", None)
        return json.dumps(processing, sort_keys=True, default=str)
    ignored_changes = parameters(current) != parameters(original["configuration"])
    return {"export_directory": str(directory), "config_dir": str(config_dir), "scan_set_id": scan_set_id,
            "sample_id": current["sample"]["sample_id"], "manifest_sha256": digest,
            "previous_revision_sha256": saved["revision_sha256"], "previous_revision": saved["metadata_revision"],
            "sources": sources, "snapshot": snapshot, "changes": changes,
            "source_processing_differs": ignored_changes}


def publish_metadata_update(preview, *, updated_by, note="", confirm=False):
    """Append exactly a fresh preview; explicit confirmation is mandatory."""
    if confirm is not True:
        raise ValueError("Explicit confirm=True is required to publish a metadata update")
    if not isinstance(updated_by, str) or not updated_by.strip():
        raise ValueError("Supply your name or username")
    if not isinstance(note, str):
        raise ValueError("The metadata update note must be text")
    if not isinstance(preview, dict):
        raise ValueError("Run the metadata preview first")
    directory, original, digest = _checked_export(preview["export_directory"])
    fresh = preview_metadata_update(directory, config_dir=preview["config_dir"])
    if preview != fresh:
        raise ValueError("Export, configuration, or metadata history changed since preview; preview again")
    if not fresh["changes"]:
        raise ValueError("No metadata changes to publish")
    history = directory / "metadata_updates"
    if history.is_symlink():
        raise ValueError("Metadata history must not be a symbolic link")
    history.mkdir(exist_ok=True)
    lock = history / ".metadata.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise RuntimeError("Another metadata update is being written; inspect a stale .metadata.lock if necessary") from error
    os.close(descriptor)
    temporary = None
    try:
        if preview_metadata_update(directory, config_dir=fresh["config_dir"]) != fresh:
            raise ValueError("Metadata update became stale while waiting for its lock; preview again")
        saved = read_export_metadata(directory / "manifest.json")
        now = datetime.now(timezone.utc)
        if saved["metadata_updated_at_utc"]:
            last = datetime.fromisoformat(saved["metadata_updated_at_utc"])
            if now <= last:
                now = last + timedelta(microseconds=1)
        event_id = now.strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex
        event = {"schema_version": 2, "event_id": event_id, "scan_set_id": original["scan_set_id"],
                 "sample_id": fresh["sample_id"], "manifest_sha256": digest,
                 "previous_revision_sha256": fresh["previous_revision_sha256"],
                 "updated_at_utc": now.isoformat(), "updated_by": updated_by.strip(), "note": note.strip(),
                 "sources": fresh["sources"], "snapshot": fresh["snapshot"], "changes": fresh["changes"]}
        temporary = history / ("." + event_id + ".incomplete")
        with temporary.open("x", encoding="utf-8") as file:
            json.dump(event, file, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        if preview_metadata_update(directory, config_dir=fresh["config_dir"]) != fresh:
            raise ValueError("Export or sources changed during publication; no update published")
        destination = history / (event_id + ".json")
        os.link(temporary, destination)  # atomic, no overwrite
        return {"export_directory": str(directory), "metadata_record": str(destination),
                "metadata_revision": event_id, "change_count": len(fresh["changes"])}
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        lock.unlink()
