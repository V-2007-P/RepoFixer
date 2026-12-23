"""Read-only PyPI metadata resolver for complete transitive wheel closures."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Literal, Protocol

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

from app.execution.dependencies import ParsedDependencyManifest, normalize_package_name
from app.execution.provisioner import BuilderEnvironmentProfile
from app.models.action_approval import ActionDependencyItem


class WheelClosureResolver(Protocol):
    """Resolves a ParsedDependencyManifest into a complete pinned wheel closure."""

    def resolve_closure(
        self,
        parsed: ParsedDependencyManifest,
        *,
        profile: BuilderEnvironmentProfile,
    ) -> tuple[ActionDependencyItem, ...]: ...


def _pick_compatible_wheel(
    urls: list[dict[str, object]],
    *,
    python_abi: str,
    cpu_arch: str,
) -> dict[str, object] | None:
    abi_tag = "cp312" if "312" in python_abi else python_abi.split("-")[0]
    arch_token = "aarch64" if cpu_arch in {"aarch64", "arm64"} else cpu_arch

    for entry in urls:
        if entry.get("packagetype") != "bdist_wheel" or entry.get("yanked"):
            continue
        fn = str(entry.get("filename") or "")
        if abi_tag in fn and arch_token in fn and ("manylinux" in fn or "linux" in fn):
            return entry

    for entry in urls:
        if entry.get("packagetype") != "bdist_wheel" or entry.get("yanked"):
            continue
        fn = str(entry.get("filename") or "")
        if fn.endswith("py3-none-any.whl"):
            return entry

    return None


def _check_pypi_provenance(
    dist_name: str,
    version: str,
    filename: str,
    *,
    timeout_seconds: float = 10.0,
) -> Literal["available", "unavailable", "unknown"]:
    url = f"https://pypi.org/integrity/{dist_name}/{version}/{filename}/provenance"
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/vnd.pypi.integrity.v1+json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            return "available" if resp.status == 200 else "unavailable"
    except urllib.error.HTTPError as err:
        if err.code == 404:
            return "unavailable"
        return "unknown"
    except Exception:
        return "unknown"


class PyPIWheelClosureResolver:
    """Resolves complete transitive bdist_wheel closures via PyPI JSON metadata only."""

    def __init__(self, *, timeout_seconds: float = 15.0) -> None:
        self._timeout = timeout_seconds

    def resolve_closure(
        self,
        parsed: ParsedDependencyManifest,
        *,
        profile: BuilderEnvironmentProfile,
    ) -> tuple[ActionDependencyItem, ...]:
        py_ver = "3.12" if "312" in profile.python_abi else "3.12"
        marker_env = {
            "python_version": py_ver,
            "python_full_version": f"{py_ver}.0",
            "sys_platform": profile.sys_platform,
            "os_name": profile.os_name,
            "platform_system": "Linux" if profile.sys_platform == "linux" else profile.sys_platform,
            "platform_machine": profile.cpu_arch,
            "implementation_name": "cpython",
            "extra": "",
        }

        queue: list[tuple[str, str, Literal["direct", "transitive"], str, tuple[str, ...]]] = []
        for spec in (*parsed.runtime_deps, *parsed.test_deps, *parsed.dev_deps):
            reason = (
                f"{spec.group} (AST: {', '.join(spec.import_evidence[:5])})"
                if spec.import_evidence
                else f"{spec.group} ({spec.source_manifest or 'manifest'})"
            )
            queue.append((spec.name, spec.specifier, "direct", reason, spec.hashes))

        resolved: dict[str, ActionDependencyItem] = {}
        while queue:
            name, spec_str, relationship, parent_or_reason, expected_hashes = queue.pop(0)
            norm = normalize_package_name(name)
            if norm in resolved:
                continue

            with urllib.request.urlopen(
                f"https://pypi.org/pypi/{name}/json",
                timeout=self._timeout,
            ) as resp:
                meta = json.loads(resp.read().decode("utf-8"))

            dist_name = str(meta["info"]["name"])
            spec_set = SpecifierSet(spec_str) if spec_str else SpecifierSet()
            candidates: list[tuple[Version, str, dict[str, object]]] = []
            for ver_str, urls in (meta.get("releases") or {}).items():
                try:
                    ver = Version(ver_str)
                except Exception:
                    continue
                if ver.is_prerelease or ver.is_devrelease:
                    continue
                if spec_str and ver not in spec_set:
                    continue
                whl = _pick_compatible_wheel(
                    urls,
                    python_abi=profile.python_abi,
                    cpu_arch=profile.cpu_arch,
                )
                if whl is not None:
                    candidates.append((ver, ver_str, whl))

            if not candidates:
                raise ValueError(
                    f"No compatible binary wheel found on PyPI for '{name}{spec_str}' "
                    f"({profile.python_abi}, {profile.cpu_arch})."
                )

            candidates.sort(key=lambda item: item[0], reverse=True)
            _, chosen_ver, chosen_whl = candidates[0]

            with urllib.request.urlopen(
                f"https://pypi.org/pypi/{name}/{chosen_ver}/json",
                timeout=self._timeout,
            ) as ver_resp:
                ver_meta = json.loads(ver_resp.read().decode("utf-8"))

            filename = str(chosen_whl["filename"])
            sha256 = str((chosen_whl.get("digests") or {}).get("sha256") or "").lower()
            if not sha256:
                raise ValueError(f"PyPI metadata missing SHA-256 digest for '{filename}'.")
            if expected_hashes:
                norm_expected = {
                    h.lower().removeprefix("sha256:").strip()
                    for h in expected_hashes
                }
                if sha256 not in norm_expected:
                    raise ValueError(
                        f"Resolved PyPI wheel '{filename}' SHA-256 '{sha256}' does not match manifest hashes."
                    )

            provenance = _check_pypi_provenance(
                dist_name,
                chosen_ver,
                filename,
                timeout_seconds=min(self._timeout, 10.0),
            )
            tag_parts = filename[:-4].split("-")
            compat_tags = "-".join(tag_parts[-3:]) if len(tag_parts) >= 3 else ""
            file_url = str(chosen_whl.get("url") or f"https://pypi.org/simple/{norm}/")

            resolved[norm] = ActionDependencyItem(
                package_name=dist_name,
                normalized_name=norm,
                version_spec=f"=={chosen_ver}",
                source=file_url,
                hashes=(f"sha256:{sha256}",),
                purpose=parent_or_reason,
                resolved_version=chosen_ver,
                wheel_filename=filename,
                wheel_sha256=sha256,
                compatibility_tags=compat_tags,
                relationship=relationship,
                parent_or_reason=parent_or_reason,
                provenance_status=provenance,
            )

            for req_str in ver_meta.get("info", {}).get("requires_dist") or ():
                req = Requirement(req_str)
                if req.marker is not None and not req.marker.evaluate(marker_env):
                    continue
                queue.append(
                    (
                        req.name,
                        str(req.specifier),
                        "transitive",
                        f"transitive of {dist_name}=={chosen_ver}",
                        (),
                    )
                )

        return tuple(
            sorted(
                resolved.values(),
                key=lambda d: (0 if d.relationship == "direct" else 1, d.normalized_name),
            )
        )
