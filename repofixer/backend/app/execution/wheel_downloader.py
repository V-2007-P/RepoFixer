"""Isolated network-restricted binary wheel downloader with PyPI-only egress allowlisting."""

from __future__ import annotations

import ipaddress
import os
import select
import shutil
import socket
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Literal, Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from app.core.config import DependencyProvisioningSettings, validate_trusted_docker_image
from app.execution.dependencies import ManifestDiagnostic, ParsedDependencyManifest, canonicalize_requirements
from app.execution.docker_runner import (
    format_missing_image_error,
    is_missing_docker_image_error,
    sanitize_output,
)
from app.execution.provisioner import ProvisioningErrorCode, _validate_allowed_index_url, _validate_safe_host_dir

ALLOWED_PYPI_DOWNLOAD_HOSTS: frozenset[str] = frozenset({"pypi.org", "files.pythonhosted.org"})
ALLOWED_PYPI_DOWNLOAD_PORTS: frozenset[int] = frozenset({443})

WheelDownloadStatus = Literal["downloaded", "failed"]


class WheelDownloadResult(BaseModel):
    """Structured result of downloading binary wheels in an isolated downloader container."""

    model_config = ConfigDict(frozen=True)

    status: WheelDownloadStatus
    error_code: ProvisioningErrorCode = "none"
    requirements_used: tuple[str, ...] = ()
    staging_dir: Path | None = None
    wheel_paths: tuple[Path, ...] = ()
    diagnostics: tuple[ManifestDiagnostic, ...] = ()
    message: str | None = None
    duration_seconds: float = 0.0


class WheelDownloadRunner(Protocol):
    """Boundary for executing isolated binary wheel downloads."""

    def download(
        self,
        *,
        manifest_dir: Path,
        staging_wheels_dir: Path,
        proxy_url: str,
        settings: DependencyProvisioningSettings,
    ) -> tuple[int, str, str, bool]:
        """Run pip download in container; returns (exit_code, stdout, stderr, timed_out)."""


def _is_ip_literal(host: str) -> bool:
    stripped = host.strip("[]")
    try:
        ipaddress.ip_address(stripped)
        return True
    except ValueError:
        return False


def is_allowed_egress_target(
    host: str,
    port: int,
    *,
    allowed_hosts: frozenset[str] = ALLOWED_PYPI_DOWNLOAD_HOSTS,
    allowed_ports: frozenset[int] = ALLOWED_PYPI_DOWNLOAD_PORTS,
    resolver=socket.getaddrinfo,
) -> tuple[bool, str, list[tuple[int, str]]]:
    """Validate target host/port against strict domain allowlist and global-IP DNS check."""
    norm_host = host.strip().lower().rstrip(".")
    if not norm_host or port not in allowed_ports:
        return False, "target port or host is not allowlisted", []
    if _is_ip_literal(norm_host):
        return False, "raw IP targets are forbidden", []
    if norm_host not in allowed_hosts:
        return False, f"domain '{norm_host}' is not in the PyPI allowlist", []

    try:
        infos = resolver(norm_host, port, type=socket.SOCK_STREAM)
    except OSError as error:
        return False, f"DNS resolution failed for '{norm_host}': {error}", []

    resolved_targets: list[tuple[int, str]] = []
    for family, _, _, _, sockaddr in infos:
        ip_str = sockaddr[0]
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError:
            return False, f"invalid resolved IP '{ip_str}'", []
        if (
            not ip_obj.is_global
            or ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
        ):
            return False, f"resolved IP '{ip_str}' is non-global or reserved", []
        resolved_targets.append((family, ip_str))

    if not resolved_targets:
        return False, f"no global addresses resolved for '{norm_host}'", []
    return True, "ok", resolved_targets


class _ThreadingProxyServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True


class AllowlistingEgressProxy:
    """Minimal HTTP CONNECT proxy enforcing PyPI-only HTTPS egress and blocking SSRF/LAN/metadata."""

    def __init__(
        self,
        *,
        bind_host: str = "127.0.0.1",
        bind_port: int = 0,
        allowed_hosts: frozenset[str] = ALLOWED_PYPI_DOWNLOAD_HOSTS,
        resolver=socket.getaddrinfo,
    ) -> None:
        self._bind_host = bind_host
        self._bind_port = bind_port
        self._allowed_hosts = allowed_hosts
        self._resolver = resolver
        self._server: _ThreadingProxyServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        if self._server is None:
            raise RuntimeError("proxy is not started")
        return int(self._server.server_address[1])

    def start(self) -> int:
        proxy = self

        class _Handler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                self.request.settimeout(15.0)
                try:
                    raw = b""
                    while b"\r\n\r\n" not in raw and len(raw) < 8192:
                        chunk = self.request.recv(4096)
                        if not chunk:
                            return
                        raw += chunk
                    head = raw.split(b"\r\n\r\n", 1)[0].decode("latin-1", errors="replace")
                    first_line = head.splitlines()[0] if head else ""
                    parts = first_line.split()
                    if len(parts) < 2 or parts[0].upper() != "CONNECT":
                        self.request.sendall(b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n")
                        return
                    target = parts[1]
                    if ":" not in target:
                        self.request.sendall(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n")
                        return
                    host, port_str = target.rsplit(":", 1)
                    try:
                        port = int(port_str)
                    except ValueError:
                        self.request.sendall(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n")
                        return

                    ok, _, resolved = is_allowed_egress_target(
                        host,
                        port,
                        allowed_hosts=proxy._allowed_hosts,
                        resolver=proxy._resolver,
                    )
                    if not ok:
                        self.request.sendall(b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n")
                        return

                    upstream: socket.socket | None = None
                    for family, ip_str in resolved:
                        try:
                            sock = socket.socket(family, socket.SOCK_STREAM)
                            sock.settimeout(15.0)
                            sock.connect((ip_str, port))
                            upstream = sock
                            break
                        except OSError:
                            continue
                    if upstream is None:
                        self.request.sendall(b"HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\n\r\n")
                        return

                    try:
                        self.request.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                        self.request.settimeout(None)
                        upstream.settimeout(None)
                        sockets = [self.request, upstream]
                        while True:
                            readable, _, errored = select.select(sockets, [], sockets, 30.0)
                            if errored or not readable:
                                break
                            for s in readable:
                                data = s.recv(16384)
                                if not data:
                                    return
                                dst = upstream if s is self.request else self.request
                                dst.sendall(data)
                    finally:
                        try:
                            upstream.close()
                        except OSError:
                            pass
                except OSError:
                    return

        self._server = _ThreadingProxyServer((self._bind_host, self._bind_port), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            finally:
                self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> AllowlistingEgressProxy:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


_PROXY_PORT = 8888
_CONTAINER_DOWNLOAD_SCRIPT = """
import os, pathlib, stat, subprocess, sys

proc = subprocess.run([sys.executable, "-m", "pip", "download", *sys.argv[1:]])
if proc.returncode != 0:
    sys.exit(proc.returncode)

wheels_dir = pathlib.Path("/wheels")
for item in sorted(wheels_dir.iterdir(), key=lambda p: p.name):
    if item.is_symlink() or not item.is_file() or not item.name.endswith(".whl"):
        sys.stderr.write(f"Unexpected non-wheel or symlink artifact in download staging: {item.name}\\n")
        sys.exit(2)
    os.chmod(item, 0o444)
    if stat.S_IMODE(item.stat().st_mode) & 0o222:
        sys.stderr.write(f"Failed to clear write bits on wheel: {item.name}\\n")
        sys.exit(2)
""".strip()
_CONTAINER_PROXY_SCRIPT = """
import ipaddress, select, socket, socketserver, sys, threading

ALLOWED_HOSTS = {"pypi.org", "files.pythonhosted.org"}
ALLOWED_PORTS = {443}

def is_ip_literal(h):
    try:
        ipaddress.ip_address(h.strip("[]"))
        return True
    except ValueError:
        return False

def resolve_allowed(host, port):
    norm = host.strip().lower().rstrip(".")
    if not norm or port not in ALLOWED_PORTS or is_ip_literal(norm) or norm not in ALLOWED_HOSTS:
        return None, 403
    try:
        infos = socket.getaddrinfo(norm, port, type=socket.SOCK_STREAM)
    except OSError:
        return None, 502
    out = []
    for fam, _, _, _, sockaddr in infos:
        ip_str = sockaddr[0]
        ip_obj = ipaddress.ip_address(ip_str)
        if not ip_obj.is_global or ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_reserved:
            return None, 403
        out.append((fam, ip_str))
    if not out:
        return None, 502
    return out, 200

class Srv(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True

class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(15.0)
        try:
            raw = b""
            while b"\\r\\n\\r\\n" not in raw and len(raw) < 8192:
                chunk = self.request.recv(4096)
                if not chunk:
                    return
                raw += chunk
            head = raw.split(b"\\r\\n\\r\\n", 1)[0].decode("latin-1", errors="replace")
            parts = (head.splitlines()[0] if head else "").split()
            if len(parts) < 2 or parts[0].upper() != "CONNECT" or ":" not in parts[1]:
                self.request.sendall(b"HTTP/1.1 403 Forbidden\\r\\nConnection: close\\r\\n\\r\\n")
                return
            host, port_s = parts[1].rsplit(":", 1)
            try:
                port = int(port_s)
            except ValueError:
                self.request.sendall(b"HTTP/1.1 400 Bad Request\\r\\nConnection: close\\r\\n\\r\\n")
                return
            targets, status_code = resolve_allowed(host, port)
            if not targets:
                reason = "Bad Gateway" if status_code == 502 else "Forbidden"
                self.request.sendall(f"HTTP/1.1 {status_code} {reason}\\r\\nConnection: close\\r\\n\\r\\n".encode("ascii"))
                return
            up = None
            for fam, ip_str in targets:
                try:
                    s = socket.socket(fam, socket.SOCK_STREAM)
                    s.settimeout(15.0)
                    s.connect((ip_str, port))
                    up = s
                    break
                except OSError:
                    continue
            if up is None:
                self.request.sendall(b"HTTP/1.1 502 Bad Gateway\\r\\nConnection: close\\r\\n\\r\\n")
                return
            try:
                self.request.sendall(b"HTTP/1.1 200 Connection Established\\r\\n\\r\\n")
                self.request.settimeout(None)
                up.settimeout(None)
                socks = [self.request, up]
                while True:
                    r, _, e = select.select(socks, [], socks, 30.0)
                    if e or not r:
                        break
                    for s in r:
                        data = s.recv(16384)
                        if not data:
                            return
                        (up if s is self.request else self.request).sendall(data)
            finally:
                try:
                    up.close()
                except OSError:
                    pass
        except OSError:
            return

srv = Srv(("0.0.0.0", 8888), Handler)
sys.stdout.write("PROXY_READY\\n")
sys.stdout.flush()
srv.serve_forever()
""".strip()


class DockerWheelDownloader:
    """Runs `pip download --only-binary=:all:` in an `--internal` network container via a PyPI-only proxy."""

    def build_proxy_args(
        self,
        *,
        container_name: str,
        network_name: str,
        settings: DependencyProvisioningSettings,
    ) -> list[str]:
        if not settings.allow_network_provisioning:
            raise ValueError("network provisioning is disabled")
        validate_trusted_docker_image(settings.builder_image)
        return [
            "docker",
            "run",
            "-d",
            "--rm",
            "--pull",
            "never",
            "--name",
            container_name,
            "--network",
            network_name,
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--user",
            "65534:65534",
            "--cpus",
            "0.5",
            "--memory",
            "128m",
            "--memory-swap",
            "128m",
            "--pids-limit",
            "32",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=16m",
            "-e",
            "HOME=/tmp",
            "-e",
            "TMPDIR=/tmp",
            settings.builder_image,
            "python3",
            "-c",
            _CONTAINER_PROXY_SCRIPT,
        ]

    def build_download_args(
        self,
        *,
        container_name: str,
        network_name: str = "repofixer-internal-net",
        manifest_dir: Path,
        staging_wheels_dir: Path,
        proxy_url: str,
        settings: DependencyProvisioningSettings,
    ) -> list[str]:
        if not settings.allow_network_provisioning:
            raise ValueError("network provisioning is disabled")
        validate_trusted_docker_image(settings.builder_image)
        index_url = _validate_allowed_index_url(settings.allowed_index_url)
        safe_manifest = _validate_safe_host_dir(manifest_dir, "manifest_dir")
        safe_wheels = _validate_safe_host_dir(staging_wheels_dir, "staging_wheels_dir")

        parsed_proxy = urllib.parse.urlparse(proxy_url.strip())
        if parsed_proxy.scheme != "http" or not parsed_proxy.hostname or not parsed_proxy.port:
            raise ValueError("proxy_url must be an http://host:port URL")

        args = [
            "docker",
            "run",
            "--rm",
            "--pull",
            "never",
            "--name",
            container_name,
            "--network",
            network_name,
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--user",
            "65534:65534",
            "--cpus",
            str(settings.cpus),
            "--memory",
            f"{settings.memory_mb}m",
            "--memory-swap",
            f"{settings.memory_mb}m",
            "--pids-limit",
            str(settings.pids_limit),
            "--tmpfs",
            f"/tmp:rw,noexec,nosuid,size={settings.tmpfs_size_mb}m",
            "-e",
            "HOME=/tmp",
            "-e",
            "TMPDIR=/tmp",
            "-e",
            "PIP_NO_CACHE_DIR=1",
            "-e",
            "PIP_DISABLE_PIP_VERSION_CHECK=1",
            "-e",
            f"HTTP_PROXY={proxy_url.strip()}",
            "-e",
            f"HTTPS_PROXY={proxy_url.strip()}",
            "-e",
            f"ALL_PROXY={proxy_url.strip()}",
            "-e",
            "NO_PROXY=",
            "-v",
            f"{safe_manifest}:/manifests:ro",
            "-v",
            f"{safe_wheels}:/wheels:rw",
            settings.builder_image,
            "python3",
            "-c",
            _CONTAINER_DOWNLOAD_SCRIPT,
            "--only-binary=:all:",
            "--no-cache-dir",
            "--disable-pip-version-check",
            "--index-url",
            index_url,
            "--dest",
            "/wheels",
            "-r",
            "/manifests/resolved-requirements.txt",
        ]
        return args

    def download(
        self,
        *,
        manifest_dir: Path,
        staging_wheels_dir: Path,
        proxy_url: str,
        settings: DependencyProvisioningSettings,
    ) -> tuple[int, str, str, bool]:
        run_hex = uuid4().hex[:12]
        network_name = f"repofixer-dl-net-{run_hex}"
        proxy_name = f"repofixer-proxy-{run_hex}"
        container_name = f"repofixer-dl-{run_hex}"
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/local/bin")}
        effective_proxy_url = f"http://{proxy_name}:{_PROXY_PORT}"

        try:
            subprocess.run(
                ["docker", "network", "create", "--internal", network_name],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
                env=env,
            )
            proxy_cmd = self.build_proxy_args(
                container_name=proxy_name,
                network_name=network_name,
                settings=settings,
            )
            subprocess.run(proxy_cmd, check=True, capture_output=True, text=True, timeout=15, env=env)
            subprocess.run(
                ["docker", "network", "connect", "bridge", proxy_name],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
                env=env,
            )
            ready, diag = self._wait_for_proxy_ready(proxy_name, env=env)
            if not ready:
                return 125, "", diag, False

            cmd = self.build_download_args(
                container_name=container_name,
                network_name=network_name,
                manifest_dir=manifest_dir,
                staging_wheels_dir=staging_wheels_dir,
                proxy_url=effective_proxy_url,
                settings=settings,
            )
            completed = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=settings.timeout_seconds,
                env=env,
            )
            stdout, _ = sanitize_output(completed.stdout or "", 65_536)
            stderr, _ = sanitize_output(completed.stderr or "", 65_536)
            if completed.returncode != 0 and is_missing_docker_image_error(stderr):
                stderr = format_missing_image_error(settings.builder_image)
            return completed.returncode, stdout, stderr, False
        except subprocess.TimeoutExpired as error:
            self._force_remove_container(container_name)
            raw_out = error.stdout.decode("utf-8", errors="replace") if isinstance(error.stdout, bytes) else (error.stdout or "")
            raw_err = error.stderr.decode("utf-8", errors="replace") if isinstance(error.stderr, bytes) else (error.stderr or "")
            stdout, _ = sanitize_output(raw_out, 65_536)
            stderr, _ = sanitize_output(raw_err, 65_536)
            return 124, stdout, stderr or "wheel download timed out", True
        except (OSError, subprocess.CalledProcessError) as error:
            err_text = getattr(error, "stderr", None) or str(error)
            err_str = str(err_text) or "docker wheel downloader failed to start"
            if is_missing_docker_image_error(err_str):
                err_str = format_missing_image_error(settings.builder_image)
            return 125, "", err_str, False
        finally:
            self._force_remove_container(container_name)
            self._force_remove_container(proxy_name)
            self._force_remove_network(network_name)

    @staticmethod
    def _wait_for_proxy_ready(
        proxy_name: str,
        *,
        env: dict[str, str],
        timeout_seconds: float = 5.0,
        poll_interval_seconds: float = 0.05,
    ) -> tuple[bool, str]:
        """Poll until the PyPI allowlist proxy container logs PROXY_READY or exits/times out."""
        deadline = time.monotonic() + timeout_seconds
        last_logs = ""
        while True:
            logs_proc = subprocess.run(
                ["docker", "logs", proxy_name],
                capture_output=True,
                text=True,
                timeout=5,
                env=env,
            )
            combined_logs = f"{logs_proc.stdout or ''}\n{logs_proc.stderr or ''}".strip()
            if combined_logs:
                last_logs = combined_logs
            if "PROXY_READY" in (logs_proc.stdout or ""):
                return True, ""

            inspect_proc = subprocess.run(
                ["docker", "inspect", "-f", "{{.State.Running}}", proxy_name],
                capture_output=True,
                text=True,
                timeout=5,
                env=env,
            )
            if inspect_proc.returncode == 0 and inspect_proc.stdout.strip().lower() == "false":
                return False, f"PyPI allowlist proxy exited before becoming ready: {last_logs or 'no output'}"[:500]

            if time.monotonic() >= deadline:
                return (
                    False,
                    f"PyPI allowlist proxy failed to become ready within {timeout_seconds:.1f}s: {last_logs or 'no output'}"[:500],
                )
            time.sleep(poll_interval_seconds)

    @staticmethod
    def _force_remove_container(container_name: str) -> None:
        try:
            subprocess.run(
                ["docker", "rm", "-f", container_name],
                capture_output=True,
                timeout=15,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/local/bin")},
            )
        except Exception:
            pass

    @staticmethod
    def _force_remove_network(network_name: str) -> None:
        try:
            subprocess.run(
                ["docker", "network", "rm", network_name],
                capture_output=True,
                timeout=15,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/local/bin")},
            )
        except Exception:
            pass


class IsolatedWheelDownloader:
    """Coordinates sanitized manifest staging, PyPI-only egress proxy, and binary-only wheel download."""

    def __init__(
        self,
        *,
        settings: DependencyProvisioningSettings | None = None,
        runner: WheelDownloadRunner | None = None,
        proxy_bind_host: str = "127.0.0.1",
        proxy_container_host: str = "host.docker.internal",
    ) -> None:
        self._settings = settings or DependencyProvisioningSettings()
        self._runner: WheelDownloadRunner = runner or DockerWheelDownloader()
        self._proxy_bind_host = proxy_bind_host
        self._proxy_container_host = proxy_container_host

    def download(
        self,
        parsed: ParsedDependencyManifest,
        *,
        extra_requirements: tuple[str, ...] = (),
    ) -> WheelDownloadResult:
        started = time.monotonic()

        if parsed.conflicts:
            return WheelDownloadResult(
                status="failed",
                error_code="dependency_conflict",
                diagnostics=parsed.conflicts,
                message=parsed.conflicts[0].message,
            )
        if parsed.unsupported_diagnostics:
            is_malformed = any(d.code == "malformed_manifest" for d in parsed.unsupported_diagnostics)
            return WheelDownloadResult(
                status="failed",
                error_code="invalid_manifest" if is_malformed else "unsupported_dependency",
                diagnostics=parsed.unsupported_diagnostics,
                message=parsed.unsupported_diagnostics[0].message,
            )
        if not parsed.is_provisionable:
            return WheelDownloadResult(
                status="failed",
                error_code="invalid_manifest",
                message="Dependency manifest is invalid or not provisionable.",
            )

        canonical_reqs = canonicalize_requirements(
            tuple([*parsed.resolved_requirements, *(r.strip() for r in extra_requirements if r.strip())])
        )
        if not canonical_reqs:
            return WheelDownloadResult(
                status="downloaded",
                error_code="none",
                requirements_used=(),
                message="No external dependencies required.",
            )

        if not self._settings.allow_network_provisioning:
            return WheelDownloadResult(
                status="failed",
                error_code="network_provisioning_disabled",
                requirements_used=canonical_reqs,
                message="Network-enabled wheel downloading is disabled by policy.",
            )

        cache_root = self._settings.cache_root
        cache_root.mkdir(parents=True, exist_ok=True)
        manifest_dir = Path(tempfile.mkdtemp(prefix=".dl-manifest-", dir=cache_root))
        staging_dir = Path(tempfile.mkdtemp(prefix=".dl-wheels-", dir=cache_root))
        succeeded = False
        try:
            os.chmod(manifest_dir, 0o755)
            # Container runs as 65534:65534 and writes downloaded wheels into /wheels:rw.
            os.chmod(staging_dir, 0o777)
            (manifest_dir / "resolved-requirements.txt").write_text(
                "\n".join(canonical_reqs) + "\n",
                encoding="utf-8",
            )

            if isinstance(self._runner, DockerWheelDownloader):
                rc, stdout, stderr, timed_out = self._runner.download(
                    manifest_dir=manifest_dir,
                    staging_wheels_dir=staging_dir,
                    proxy_url=f"http://repofixer-proxy:{_PROXY_PORT}",
                    settings=self._settings,
                )
            else:
                with AllowlistingEgressProxy(bind_host=self._proxy_bind_host) as proxy:
                    proxy_url = f"http://{self._proxy_container_host}:{proxy.port}"
                    rc, stdout, stderr, timed_out = self._runner.download(
                        manifest_dir=manifest_dir,
                        staging_wheels_dir=staging_dir,
                        proxy_url=proxy_url,
                        settings=self._settings,
                    )

            duration = round(time.monotonic() - started, 4)
            if timed_out:
                return WheelDownloadResult(
                    status="failed",
                    error_code="provisioning_timeout",
                    requirements_used=canonical_reqs,
                    message=stderr or "Wheel download timed out.",
                    duration_seconds=duration,
                )

            if rc != 0:
                combined = f"{stderr}\n{stdout}".lower()
                no_wheel = (
                    "no matching distribution" in combined
                    or "could not find a version" in combined
                    or "no wheels" in combined
                    or "only-binary" in combined
                )
                return WheelDownloadResult(
                    status="failed",
                    error_code="no_compatible_wheel" if no_wheel else "provisioning_failed",
                    requirements_used=canonical_reqs,
                    message=(stderr or stdout or f"pip download exited with code {rc}")[:500],
                    duration_seconds=duration,
                )

            wheels: list[Path] = []
            for item in sorted(staging_dir.iterdir()):
                if item.is_symlink() or not item.is_file() or not item.name.endswith(".whl"):
                    return WheelDownloadResult(
                        status="failed",
                        error_code="wheel_verification_failed",
                        requirements_used=canonical_reqs,
                        message=f"Unexpected non-wheel or symlink artifact in download staging: {item.name}",
                        duration_seconds=duration,
                    )
                mode = stat.S_IMODE(item.stat().st_mode)
                # On Linux, container-finalized 0444 wheels have zero write bits (0o222).
                # On macOS Docker Desktop (VirtioFS), container-created files map to host-owner 0o644,
                # so reject any group/other write bits (0o022) while container script enforces 0o444 inside Linux.
                disallowed_write_bits = 0o022 if sys.platform == "darwin" else 0o222
                if mode & disallowed_write_bits:
                    return WheelDownloadResult(
                        status="failed",
                        error_code="wheel_verification_failed",
                        requirements_used=canonical_reqs,
                        message=f"Downloaded wheel has unsafe writable permissions ({oct(mode)}): {item.name}",
                        duration_seconds=duration,
                    )
                if not os.access(item, os.R_OK):
                    return WheelDownloadResult(
                        status="failed",
                        error_code="wheel_verification_failed",
                        requirements_used=canonical_reqs,
                        message=f"Downloaded wheel is not readable by host: {item.name}",
                        duration_seconds=duration,
                    )
                wheels.append(item)

            if not wheels:
                return WheelDownloadResult(
                    status="failed",
                    error_code="no_compatible_wheel",
                    requirements_used=canonical_reqs,
                    message="No compatible binary wheels were downloaded.",
                    duration_seconds=duration,
                )

            succeeded = True
            return WheelDownloadResult(
                status="downloaded",
                error_code="none",
                requirements_used=canonical_reqs,
                staging_dir=staging_dir,
                wheel_paths=tuple(wheels),
                duration_seconds=duration,
            )
        finally:
            shutil.rmtree(manifest_dir, ignore_errors=True)
            if not succeeded:
                shutil.rmtree(staging_dir, ignore_errors=True)
            elif staging_dir.exists():
                os.chmod(staging_dir, 0o755)
