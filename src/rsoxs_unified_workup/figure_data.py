"""Experimental, plot-time numerical figure snapshots and offline SVG/Canvas reports.

The scientific exporter and PNG archive are deliberately independent of this API.
No fits or scientific calculations are performed here. Matplotlib supplies the
vector drawing recipe; numerical images/meshes are rendered by the browser.
"""

import base64
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


_session = None


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n").encode()


def _hash(data):
    return hashlib.sha256(data).hexdigest()


class ArrayStore:
    """Lossless, content-addressed arrays; NaNs and masks are not JSON numbers."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.entries = {}

    def put(self, values):
        array = np.ascontiguousarray(values)
        if array.dtype.kind not in "buif":
            raise TypeError(f"Unsupported figure array dtype: {array.dtype}")
        dtype = array.dtype.newbyteorder("<")
        array = array.astype(dtype, copy=False)
        raw = array.tobytes()
        header = {"dtype": dtype.str, "shape": list(array.shape)}
        key = _hash(_json_bytes(header) + raw)
        if key not in self.entries:
            data = gzip.compress(raw, compresslevel=6, mtime=0)
            path = self.directory / f"{key}.bin.gz"
            path.write_bytes(data)
            self.entries[key] = dict(header, filename=path.name,
                                     sha256=_hash(data), raw_bytes=len(raw))
        return key

    def masked(self, values):
        array = np.ma.asarray(values)
        return {"values": self.put(array.data),
                "mask": self.put(np.ma.getmaskarray(array)) if np.ma.is_masked(array) else None}


def _numeric(artist, store):
    """Keep original plotted values separately from vector paths/display colors."""
    from matplotlib.collections import Collection, QuadMesh
    from matplotlib.image import AxesImage
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    from matplotlib.colors import Normalize, BoundaryNorm

    item = {"artist_type": type(artist).__name__, "label": str(artist.get_label())}
    if artist.axes is not None:
        item["axes_title"] = artist.axes.get_title()
        item["axes_labels"] = [artist.axes.get_xlabel(), artist.axes.get_ylabel()]
    if isinstance(artist, Line2D):
        item.update(x=store.masked(artist.get_xdata(orig=False)),
                    y=store.masked(artist.get_ydata(orig=False)))
    if isinstance(artist, Collection):
        item["offsets"] = store.masked(artist.get_offsets())
        if not isinstance(artist, QuadMesh):
            item["paths"] = [{"vertices": store.put(path.vertices),
                              "codes": store.put(path.codes) if path.codes is not None else None}
                             for path in artist.get_paths()]
    if isinstance(artist, Patch):
        path = artist.get_path()
        item["patch_path"] = {"vertices": store.put(artist.get_patch_transform().transform(path.vertices)),
                              "codes": store.put(path.codes) if path.codes is not None else None}
        if isinstance(artist, Rectangle):
            item["rectangle"] = list(map(float, (artist.get_x(), artist.get_y(), artist.get_width(), artist.get_height())))
    if isinstance(artist, (AxesImage, Collection)) and artist.get_array() is not None:
        item["array"] = store.masked(artist.get_array())
        norm = artist.norm
        # Explicitly record non-linear mapping; never label RGB(A) as intensity.
        info = {"type": type(norm).__name__, "clip": bool(norm.clip)}
        for name in ("vmin", "vmax", "vcenter", "linthresh", "linscale", "base"):
            value = getattr(norm, name, None)
            if value is not None and np.isfinite(value):
                info[name] = float(value)
        if isinstance(norm, BoundaryNorm):
            info["boundaries"] = store.put(norm.boundaries)
        item["norm"] = info
        item["editable_linear"] = type(norm) is Normalize
        cmap = artist.get_cmap()
        item["cmap"] = {"name": cmap.name,
                        "lut": store.put(cmap(np.linspace(0, 1, 256), bytes=True)),
                        "bad": store.put(np.asarray(cmap.get_bad() * 255, dtype=np.uint8)),
                        "under": store.put(np.asarray(cmap.get_under() * 255, dtype=np.uint8)),
                        "over": store.put(np.asarray(cmap.get_over() * 255, dtype=np.uint8))}
    if isinstance(artist, AxesImage):
        item.update(extent=[float(x) for x in artist.get_extent()], origin=artist.origin,
                    interpolation=artist.get_interpolation())
    if isinstance(artist, QuadMesh):
        item["coordinates"] = store.put(artist.get_coordinates())
    return item


def _snapshot(figure, info, store):
    """SVG vector scene plus Canvas layers, with original numerical artist data."""
    import matplotlib as mpl
    from matplotlib.backends.backend_svg import RendererSVG, _generate_transform
    from matplotlib.collections import Collection, QuadMesh
    from matplotlib.image import AxesImage
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    layers, numeric = [], []
    current = [None]

    class RecipeRenderer(RendererSVG):
        def option_image_nocomposite(self):
            return True

        def _layer(self, gc, bounds, data, *, clip=True):
            x, y, w, h = map(float, bounds)
            if not all(np.isfinite([x, y, w, h])) or w <= 0 or h <= 0:
                return
            data.update(bounds=[x, y, w, h], artist=current[0])
            key = str(len(layers))
            layers.append(data)
            self.writer.start("g", **(self._get_clip_attrs(gc) if clip else {}))
            self.writer.start("foreignObject", x=str(x), y=str(y), width=str(w), height=str(h))
            self.writer.element("canvas", attrib={"xmlns": "http://www.w3.org/1999/xhtml",
                                                  "data-layer": key,
                                                  "style": "width:100%;height:100%;display:block"})
            self.writer.end("foreignObject")
            self.writer.end("g")

        def draw_image(self, gc, x, y, im, transform=None):
            h, w = im.shape[:2]
            if not w or not h:
                return
            # The renderer's RGBA numerical buffer retains exact interpolation,
            # log scaling, alpha, cropping, and mask overlays for initial display.
            # Original scalar/boolean/RGBA input is preserved in `artists` too.
            image_id = store.put(im)
            if transform is None:
                width, height = 72 * w / self.image_dpi, 72 * h / self.image_dpi
                self._layer(gc, (x, self.height - y - height, width, height),
                            {"kind": "image", "rgba": image_id, "flip_y": True})
            else:
                # Matplotlib uses this for interpolation='none'. Preserve its
                # affine transform instead of treating source pixels as SVG units.
                from matplotlib.transforms import Affine2D
                matrix = (Affine2D().scale(1 / w, 1 / h) + transform +
                          Affine2D().translate(x, y).scale(1, -1).translate(0, self.height))
                self.writer.start("g", **self._get_clip_attrs(gc))
                self.writer.start("g", transform=_generate_transform([("matrix", matrix.frozen())]))
                self._layer(gc, (0, 0, w, h),
                            {"kind": "image", "rgba": image_id, "flip_y": False}, clip=False)
                self.writer.end("g")
                self.writer.end("g")

        def draw_quad_mesh(self, gc, transform, mesh_width, mesh_height, coordinates,
                           offsets, offset_transform, facecolors, antialiased, edgecolors):
            if np.any(np.asarray(offsets)) or len(edgecolors):
                raise ValueError("Data-backed meshes currently require no offsets/edge strokes")
            xy = transform.transform(coordinates.reshape(-1, 2)).reshape(coordinates.shape)
            xy[..., 1] = self.height - xy[..., 1]
            if not np.isfinite(xy).all():
                raise ValueError("Nonfinite mesh geometry cannot be archived")
            lo = xy.reshape(-1, 2).min(axis=0)
            hi = xy.reshape(-1, 2).max(axis=0)
            rectilinear = (np.allclose(xy[..., 0], xy[0:1, :, 0], rtol=0, atol=1e-9) and
                           np.allclose(xy[..., 1], xy[:, 0:1, 1], rtol=0, atol=1e-9))
            data = {"kind": "mesh", "shape": [mesh_height, mesh_width],
                    # Browser display colors are bytes, not scientific values.
                    # The original mesh array remains lossless in `artists`.
                    "colors": store.put(np.rint(facecolors * 255).astype(np.uint8)),
                    "rectilinear": rectilinear}
            if rectilinear:
                data.update(x=store.put(xy[0, :, 0] - lo[0]), y=store.put(xy[:, 0, 1] - lo[1]))
            else:
                data["xy"] = store.put(xy - lo)
            self._layer(gc, (*lo, *(hi - lo)), data)

        def draw_path_collection(self, gc, master_transform, paths, all_transforms,
                                 offsets, offset_trans, facecolors, edgecolors,
                                 linewidths, linestyles, antialiaseds, urls, offset_position):
            if len(offsets) < 2000:
                return super().draw_path_collection(gc, master_transform, paths, all_transforms,
                    offsets, offset_trans, facecolors, edgecolors, linewidths, linestyles,
                    antialiaseds, urls, offset_position)
            # Avoid millions of SVG <use> elements for pixel-mask scatter overlays.
            codes = [self._convert_path(path, trans.frozen().scale(1, -1), simplify=False)
                     for path, trans in self._iter_collection_raw_paths(master_transform, paths, all_transforms)]
            entries = []
            for x, y, code, gc0, face in self._iter_collection(gc, codes, offsets, offset_trans,
                facecolors, edgecolors, linewidths, linestyles, antialiaseds, urls, offset_position):
                if np.isfinite([x, y]).all():
                    entries.append([float(x), float(self.height - y), code, self._get_style(gc0, face)])
            self._layer(gc, (0, 0, self.width, self.height), {"kind": "paths", "entries": entries})

        def draw_markers(self, gc, marker_path, marker_trans, path, trans, rgbFace=None):
            if len(path.vertices) < 2000:
                return super().draw_markers(gc, marker_path, marker_trans, path, trans, rgbFace)
            from matplotlib.transforms import Affine2D
            code = self._convert_path(marker_path, marker_trans + Affine2D().scale(1, -1), simplify=False)
            points = self._make_flip_transform(trans).transform(path.vertices)
            points = points[np.isfinite(points).all(axis=1)]
            self._layer(gc, (0, 0, self.width, self.height),
                        {"kind": "markers", "path": code, "points": store.put(points),
                         "style": self._get_style(gc, rgbFace)})

    original_dpi = figure.dpi
    axes_state = [(ax, ax.get_position().frozen(), ax.get_position(original=True).frozen(),
                   ax.get_in_layout()) for ax in figure.axes]
    patches = []
    buffer = io.StringIO()
    try:
        figure.set_dpi(72)
        for artist in figure.findobj():
            if isinstance(artist, (AxesImage, Collection, Line2D, Patch)):
                # Include axis tick lines and colorbars, as well as data artists.
                index = len(numeric)
                numeric.append(None)
                original_draw = artist.draw
                instance_draw = artist.__dict__.get("draw")
                rasterized = artist.get_rasterized()
                artist.set_rasterized(False)

                def draw(renderer, artist=artist, index=index, original_draw=original_draw):
                    before = current[0]
                    current[0] = index
                    try:
                        result = original_draw(renderer)
                        numeric[index] = _numeric(artist, store)
                        return result
                    finally:
                        current[0] = before

                artist.draw = draw
                patches.append((artist, instance_draw, rasterized))
        with mpl.rc_context({"svg.fonttype": "path", "svg.image_inline": True,
                             "image.composite_image": False}):
            renderer = RecipeRenderer(*(figure.get_size_inches() * 72), buffer,
                                      image_dpi=original_dpi, metadata={"Date": None})
            figure.draw(renderer)
            renderer.finalize()
        svg = buffer.getvalue()
        if "data:image/" in svg or "<image" in svg:
            raise ValueError("Unexpected raster image in numerical figure recipe")
        # SVG may include artist hyperlinks; reports must remain wholly offline.
        svg = re.sub(r'(<a\b[^>]*)(?:xlink:href|href)="[^"]*"', r'\1', svg)
        axes = [{"title": ax.get_title(), "xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(),
                 "xlim": list(map(float, ax.get_xlim())), "ylim": list(map(float, ax.get_ylim())),
                 "xscale": ax.get_xscale(), "yscale": ax.get_yscale(),
                 "position": list(map(float, ax.get_position().bounds))} for ax in figure.axes]
        return dict(info, svg=svg, layers=layers, artists=numeric, axes=axes,
                    size_inches=list(map(float, figure.get_size_inches())),
                    matplotlib_version=mpl.__version__)
    finally:
        for artist, previous, rasterized in patches:
            if previous is None:
                artist.__dict__.pop("draw", None)
            else:
                artist.draw = previous
            artist.set_rasterized(rasterized)
        figure.set_dpi(original_dpi)
        for ax, active, original, in_layout in axes_state:
            ax._set_position(original, which="original")
            ax._set_position(active, which="active")
            ax.set_in_layout(in_layout)


class CaptureSession:
    def __init__(self, scan_set_id, notebook_path=None):
        self.scan_set_id = str(scan_set_id)
        self.notebook_path = Path(notebook_path) if notebook_path else None
        self.temporary = tempfile.TemporaryDirectory(prefix="rsoxs-figure-data-")
        self.root = Path(self.temporary.name)
        self.store = ArrayStore(self.root / "arrays")
        self.records = {}
        self.failures = {}
        self.cell = "script"
        self.source = ""
        self.known_cells = {}
        if self.notebook_path:
            notebook = json.loads(self.notebook_path.read_text())
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    source = "".join(cell["source"]).strip()
                    self.known_cells[_hash(source.encode())] = cell.get("id", _hash(source.encode()))

    def begin_cell(self, info):
        self.source = info.raw_cell
        digest = _hash(self.source.strip().encode())
        if self.notebook_path:
            # Refresh IDs after saved source edits; output/serialization edits
            # never enter this identity mapping.
            try:
                notebook = json.loads(self.notebook_path.read_text())
                self.known_cells.update({_hash("".join(c["source"]).strip().encode()): c.get("id", "")
                                         for c in notebook["cells"] if c["cell_type"] == "code"})
            except (OSError, ValueError):
                warnings.warn("Could not read saved notebook cell IDs; using code hashes for this execution")
        self.cell = self.known_cells.get(digest, digest)
        try:
            from IPython import get_ipython
            kernel = getattr(get_ipython(), "kernel", None)
            metadata = kernel.get_parent().get("metadata", {}) if kernel is not None else {}
            identity = metadata.get("cellId", metadata.get("cell_id"))
            if isinstance(identity, str) and identity:
                self.cell = "kernel:" + identity
        except (ImportError, AttributeError):
            pass
        self.records.pop(self.cell, None)
        self.failures.pop(self.cell, None)

    def end_cell(self, result):
        if (result.error_in_exec or result.error_before_exec) and self.records.get(self.cell):
            self.failures[self.cell] = "The plotting cell ended with an error; rerun it successfully"

    def capture(self, figure, info):
        # Rerunning a plotting cell replaces that cell's snapshots, not all figures.
        try:
            record = _snapshot(figure, info, self.store)
            record.update(cell_id=self.cell, cell_source=self.source,
                          captured_at_utc=datetime.now(timezone.utc).isoformat())
            # UUID avoids overwriting on reruns; old temporary arrays are deduped.
            import uuid
            path = self.root / f"figure-{uuid.uuid4().hex}.json"
            path.write_bytes(_json_bytes(record))
            self.records.setdefault(self.cell, []).append(path)
        except Exception as error:
            self.failures[self.cell] = f"{info['name']}: {type(error).__name__}: {error}"
            warnings.warn("Figure-data capture failed (ordinary display is unchanged): " +
                          self.failures[self.cell], RuntimeWarning, stacklevel=2)


def start_capture(scan_set_id, *, notebook_path=None):
    """Start/reset an opt-in session before running any plotting cells."""
    global _session
    stop_capture()
    _session = CaptureSession(scan_set_id, notebook_path)
    try:
        from IPython import get_ipython
        shell = get_ipython()
        if shell is not None:
            shell.events.register("pre_run_cell", _session.begin_cell)
            shell.events.register("post_run_cell", _session.end_cell)
    except ImportError:
        pass
    return {"scan_set_id": _session.scan_set_id, "capture_directory": str(_session.root)}


def stop_capture():
    global _session
    if _session is None:
        return
    try:
        from IPython import get_ipython
        shell = get_ipython()
        if shell is not None:
            for event, method in (("pre_run_cell", _session.begin_cell), ("post_run_cell", _session.end_cell)):
                if method in shell.events.callbacks[event]:
                    shell.events.unregister(event, method)
    except ImportError:
        pass
    _session.temporary.cleanup()
    _session = None


def capture_named_figure(figure, info):
    if _session is not None:
        _session.capture(figure, info)


def save_figure_data(save_summary, configuration):
    """Atomically attach immutable, captured figure recipes to one completed export."""
    if _session is None:
        raise RuntimeError("Start figure-data capture in the setup cell, then rerun the plotting cells")
    if _session.failures:
        raise RuntimeError("Incomplete figure capture; fix/rerun these cells: " + str(_session.failures))
    from rsoxs_unified_workup.outputs import _json_ready
    root = Path(save_summary["output_directory"]).resolve()
    manifest_path = Path(save_summary["manifest"]).resolve()
    store = Path(save_summary["zarr_store"]).resolve()
    if manifest_path != root / "manifest.json" or store != root / "workup.zarr":
        raise ValueError("save_summary must identify one exact export")
    if not (store / ".zmetadata").is_file() or not (store / ".zgroup").is_file():
        raise ValueError("Scientific export is not finalized")
    raw_manifest = manifest_path.read_bytes()
    manifest = json.loads(raw_manifest)
    if (manifest.get("configuration") != _json_ready(configuration) or
        manifest.get("scan_set_id") != _session.scan_set_id or
        manifest.get("zarr_store") != "workup.zarr" or
        set(manifest.get("zarr_groups", [])) != set(save_summary["groups"])):
        raise ValueError("Capture session/configuration does not match this scientific export")
    records = [json.loads(path.read_bytes()) for paths in _session.records.values() for path in paths]
    if not records:
        raise ValueError("No figures were captured; rerun the named plotting cells")
    destination = root / "figure_data"
    lock = root / ".figure-data.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.close(descriptor)
        if destination.exists():
            raise FileExistsError(f"Figure-data archive already exists: {destination}")
        with tempfile.TemporaryDirectory(prefix=".figure-data.incomplete-", dir=root) as temp:
            staging = Path(temp)
            used = set()
            def references(value):
                if isinstance(value, str) and value in _session.store.entries:
                    used.add(value)
                elif isinstance(value, dict):
                    for child in value.values(): references(child)
                elif isinstance(value, list):
                    for child in value: references(child)
            references(records)
            (staging / "arrays").mkdir()
            for key in used:
                entry = _session.store.entries[key]
                shutil.copyfile(_session.store.directory / entry["filename"], staging / "arrays" / entry["filename"])
            index = {"schema_version": 1, "scan_set_id": _session.scan_set_id,
                     "export_manifest_sha256": _hash(raw_manifest),
                     "saved_at_utc": datetime.now(timezone.utc).isoformat(),
                     "arrays": {key: _session.store.entries[key] for key in sorted(used)},
                     "figures": records,
                     "provenance_note": "Actual plot-time artist arrays and vector recipe; not recalculated fits. "
                        "Each cell's last successful captured execution is kept. Earlier cells can still reflect "
                        "earlier processing choices; the export hash identifies the associated save, not proof "
                        "that every cell was rerun. No PNGs or executed-notebook snapshot are included."}
            index["renderer_sources"] = {}
            for name in ("figure_data.py", "figure_data_viewer.html"):
                code = Path(__file__).with_name(name).read_bytes()
                (staging / name).write_bytes(code)
                index["renderer_sources"][name] = _hash(code)
            if _session.notebook_path:
                notebook = json.loads(_session.notebook_path.read_text())
                for cell in notebook["cells"]:
                    if cell["cell_type"] == "code":
                        cell["outputs"] = []
                        cell["execution_count"] = None
                snapshot = _json_bytes(notebook)
                (staging / "workup_sources.ipynb").write_bytes(snapshot)
                index["notebook_sources_sha256"] = _hash(snapshot)
            (staging / "figure_data_manifest.json").write_bytes(_json_bytes(index))
            staging.rename(destination)
    finally:
        lock.unlink()
    return {"figure_data_directory": str(destination), "figure_count": len(records),
            "array_count": len(used), "archive_bytes": sum(p.stat().st_size for p in destination.rglob("*") if p.is_file())}


def load_archive(export_directory):
    """Read/verify one relocatable archive; no fallback to older exports or PNGs."""
    root = Path(export_directory).resolve()
    archive = root / "figure_data"
    index = json.loads((archive / "figure_data_manifest.json").read_bytes())
    if index.get("schema_version") != 1:
        raise ValueError("Unsupported figure-data schema")
    if index["export_manifest_sha256"] != _hash((root / "manifest.json").read_bytes()):
        raise ValueError("Scientific export manifest changed after figure capture")
    manifest = json.loads((root / "manifest.json").read_bytes())
    if index["scan_set_id"] != manifest["scan_set_id"]:
        raise ValueError("Wrong scan set in figure-data archive")
    arrays = {}
    for key, entry in index["arrays"].items():
        filename = entry["filename"]
        if not re.fullmatch(r"[0-9a-f]{64}\.bin\.gz", filename) or filename != key + ".bin.gz":
            raise ValueError("Unsafe figure-array path")
        data = (archive / "arrays" / filename).read_bytes()
        if _hash(data) != entry["sha256"]:
            raise ValueError(f"Figure array changed: {filename}")
        dtype = np.dtype(entry["dtype"])
        if dtype.kind not in "buif" or dtype.itemsize not in (1, 2, 4, 8):
            raise ValueError("Unsupported array dtype")
        expected = int(np.prod(entry["shape"], dtype=object)) * dtype.itemsize
        raw = gzip.decompress(data)
        if expected != entry["raw_bytes"] or len(raw) != expected:
            raise ValueError("Invalid figure-array size")
        if _hash(_json_bytes({"dtype": entry["dtype"], "shape": entry["shape"]}) + raw) != key:
            raise ValueError("Figure-array header/content hash mismatch")
        arrays[key] = dict(entry, data=base64.b64encode(data).decode())
    if "notebook_sources_sha256" in index and _hash((archive / "workup_sources.ipynb").read_bytes()) != index["notebook_sources_sha256"]:
        raise ValueError("Notebook source snapshot changed")
    for name, digest in index.get("renderer_sources", {}).items():
        if name not in ("figure_data.py", "figure_data_viewer.html") or _hash((archive / name).read_bytes()) != digest:
            raise ValueError("Renderer source snapshot changed")
    return index, arrays


def build_figure_report(export_directories, output_path):
    """Build an offline snapshot from supplied exports, without touching their data."""
    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "figures": [], "arrays": {}, "warnings": []}
    for directory in export_directories:
        root = Path(directory).resolve()
        try:
            index, arrays = load_archive(root)
        except FileNotFoundError:
            payload["warnings"].append(f"No data-backed figures for {root.name}; older exports are not substituted")
            continue
        payload["arrays"].update(arrays)
        # load_archive verified this immutable scientific manifest's hash.
        from rsoxs_unified_workup.catalog import _workup_annotations, read_export_metadata, sample_description
        from rsoxs_unified_workup.presentation import present_figure
        saved = read_export_metadata(root / "manifest.json")
        manifest, effective = saved["manifest"], saved["effective_manifest"]
        annotations = _workup_annotations(effective)
        sample = effective["configuration"]["sample"]
        revision = {key: saved[key] for key in ("metadata_revision", "metadata_updated_at_utc",
                   "metadata_updated_by", "metadata_update_count", "metadata_record", "revision_sha256")}
        occurrences = {}
        for figure in index["figures"]:
            family = figure["name"].replace(index["scan_set_id"], "{scan-set}")
            occurrences[family] = occurrences.get(family, 0) + 1
            presented = present_figure(figure, manifest["configuration"]["sample"], sample) if saved["metadata_revision"] else figure
            payload["figures"].append(dict(presented, scan_set_id=index["scan_set_id"],
                sample_description=sample_description(sample), metadata_update=revision,
                workup_metadata=effective.get("workup_metadata"), annotations=annotations,
                review_status=manifest.get("review_status", "unknown"),
                figure_key=f"{family}#{occurrences[family]}", figure_family=family,
                occurrence=occurrences[family]))
    if not payload["figures"]:
        raise ValueError("No captured figure-data archives found; run a workup with capture enabled first")
    template = Path(__file__).with_name("figure_data_viewer.html").read_text()
    data = _json_bytes(payload).decode().replace("<", "\\u003c")
    html = template.replace("__FIGURE_DATA__", data)
    path = Path(output_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=".figure-report-", suffix=".html", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(html.encode())
            file.flush()
            os.fsync(file.fileno())
            temporary.chmod(0o644)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return {"report_path": str(path), "figure_count": len(payload["figures"]), "report_bytes": path.stat().st_size}
