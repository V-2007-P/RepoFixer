"""Safe static extraction and .dist-info materialization for repository pytest11 plugins."""

from __future__ import annotations

import configparser
from pathlib import Path
import re
import tomllib

from pydantic import BaseModel, ConfigDict, Field

_MAX_METADATA_FILE_BYTES = 512 * 1024
_DIST_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EP_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EP_VALUE_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*(?::[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)?$"
)
_STATIC_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]*$")


class PytestPluginEntryPoint(BaseModel):
    """Validated pytest11 entry-point declaration."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    value: str = Field(min_length=1)


class RepoPytestPluginMetadata(BaseModel):
    """Static metadata required to register repository-provided pytest11 plugins."""

    model_config = ConfigDict(frozen=True)

    package_name: str = Field(min_length=1)
    version: str = Field(default="0.0.0", min_length=1)
    entry_points: tuple[PytestPluginEntryPoint, ...] = Field(min_length=1)
    needs_src_pythonpath: bool = False


def _safe_read_text(root: Path, filename: str) -> str | None:
    candidate = root / filename
    if not candidate.exists() or candidate.is_symlink() or not candidate.is_file():
        return None
    try:
        resolved = candidate.resolve()
        resolved.relative_to(root.resolve())
        if resolved.stat().st_size > _MAX_METADATA_FILE_BYTES:
            return None
        return resolved.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None


def _normalize_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name.strip()).lower()


def _collect_validated_entry_points(raw_mapping: object) -> list[PytestPluginEntryPoint]:
    if not isinstance(raw_mapping, dict):
        return []
    entries: list[PytestPluginEntryPoint] = []
    for raw_name, raw_val in raw_mapping.items():
        if not isinstance(raw_name, str) or not isinstance(raw_val, str):
            continue
        name = raw_name.strip()
        value = raw_val.strip()
        if _EP_NAME_RE.fullmatch(name) and _EP_VALUE_RE.fullmatch(value):
            entries.append(PytestPluginEntryPoint(name=name, value=value))
    return entries


def extract_pytest_plugin_metadata(workspace_path: Path) -> RepoPytestPluginMetadata | None:
    """Statically parse pytest11 entry-point declarations from pyproject.toml or setup.cfg.

    Never executes setup.py, build backends, or repository code.
    """
    root = workspace_path.resolve()
    if not root.exists() or not root.is_dir():
        return None

    package_name = ""
    version = "0.0.0"
    entry_points: list[PytestPluginEntryPoint] = []

    pyproject_text = _safe_read_text(root, "pyproject.toml")
    if pyproject_text is not None:
        try:
            data = tomllib.loads(pyproject_text)
        except Exception:
            data = {}
        if isinstance(data, dict):
            project = data.get("project")
            if isinstance(project, dict):
                raw_name = project.get("name")
                if isinstance(raw_name, str) and _DIST_NAME_RE.fullmatch(raw_name.strip()):
                    package_name = raw_name.strip()
                raw_ver = project.get("version")
                if isinstance(raw_ver, str) and _STATIC_VERSION_RE.fullmatch(raw_ver.strip()):
                    version = raw_ver.strip()
                eps = project.get("entry-points")
                if isinstance(eps, dict):
                    entry_points.extend(_collect_validated_entry_points(eps.get("pytest11")))

            tool = data.get("tool")
            if isinstance(tool, dict):
                poetry = tool.get("poetry")
                if isinstance(poetry, dict):
                    if not package_name:
                        raw_name = poetry.get("name")
                        if isinstance(raw_name, str) and _DIST_NAME_RE.fullmatch(raw_name.strip()):
                            package_name = raw_name.strip()
                    plugins = poetry.get("plugins")
                    if isinstance(plugins, dict):
                        entry_points.extend(_collect_validated_entry_points(plugins.get("pytest11")))

    setup_cfg_text = _safe_read_text(root, "setup.cfg")
    if setup_cfg_text is not None:
        parser = configparser.ConfigParser()
        try:
            parser.read_string(setup_cfg_text)
        except Exception:
            parser = configparser.ConfigParser()
        if not package_name and parser.has_option("metadata", "name"):
            raw_name = parser.get("metadata", "name").strip()
            if _DIST_NAME_RE.fullmatch(raw_name):
                package_name = raw_name
        if version == "0.0.0" and parser.has_option("metadata", "version"):
            raw_ver = parser.get("metadata", "version").strip()
            if _STATIC_VERSION_RE.fullmatch(raw_ver):
                version = raw_ver
        if parser.has_option("options.entry_points", "pytest11"):
            raw_block = parser.get("options.entry_points", "pytest11")
            for line in raw_block.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                ep_name, ep_val = stripped.split("=", 1)
                ep_name = ep_name.strip()
                ep_val = ep_val.strip()
                if _EP_NAME_RE.fullmatch(ep_name) and _EP_VALUE_RE.fullmatch(ep_val):
                    entry_points.append(PytestPluginEntryPoint(name=ep_name, value=ep_val))

    if not entry_points:
        return None

    deduped = tuple({ep.name: ep for ep in entry_points}.values())
    resolved_pkg = package_name or _normalize_dist_name(root.name) or "repofixer_local_plugin"

    needs_src = False
    src_dir = root / "src"
    if src_dir.is_dir() and not src_dir.is_symlink():
        for ep in deduped:
            top_mod = ep.value.split(":", 1)[0].split(".", 1)[0]
            root_has = (root / f"{top_mod}.py").is_file() or (root / top_mod).is_dir()
            src_has = (src_dir / f"{top_mod}.py").is_file() or (src_dir / top_mod).is_dir()
            if src_has and not root_has:
                needs_src = True
                break

    return RepoPytestPluginMetadata(
        package_name=resolved_pkg,
        version=version,
        entry_points=deduped,
        needs_src_pythonpath=needs_src,
    )


def materialize_pytest_plugin_dist_info(metadata: RepoPytestPluginMetadata, target_dir: Path) -> Path:
    """Write minimal, read-only .dist-info metadata for pytest11 plugin discovery."""
    target_dir.mkdir(parents=True, exist_ok=True)
    target_dir.chmod(0o755)
    dist_name = _normalize_dist_name(metadata.package_name)
    dist_info = target_dir / f"{dist_name}-{metadata.version}.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    dist_info.chmod(0o755)

    meta_file = dist_info / "METADATA"
    meta_file.write_text(
        f"Metadata-Version: 2.1\nName: {metadata.package_name}\nVersion: {metadata.version}\n",
        encoding="utf-8",
    )
    meta_file.chmod(0o644)

    ep_lines = ["[pytest11]"]
    for ep in metadata.entry_points:
        ep_lines.append(f"{ep.name} = {ep.value}")
    ep_file = dist_info / "entry_points.txt"
    ep_file.write_text("\n".join(ep_lines) + "\n", encoding="utf-8")
    ep_file.chmod(0o644)
    return dist_info
