"""Focused unit tests for M2 IsolatedWheelDownloader, DockerWheelDownloader, and AllowlistingEgressProxy."""

from __future__ import annotations

import os
import shutil
import socket
from pathlib import Path

import pytest

from app.core.config import DependencyProvisioningSettings
from app.execution.dependencies import DependencySpec, ManifestDiagnostic, ParsedDependencyManifest
from app.execution.wheel_downloader import (
    AllowlistingEgressProxy,
    DockerWheelDownloader,
    IsolatedWheelDownloader,
    is_allowed_egress_target,
)


def _parsed(reqs: tuple[str, ...]) -> ParsedDependencyManifest:
    specs = tuple(
        DependencySpec(
            name=r.split("==")[0],
            normalized_name=r.split("==")[0].lower(),
            specifier="",
            group="runtime",
            source_manifest="pyproject.toml",
        )
        for r in reqs
    )
    return ParsedDependencyManifest(
        manifests_found=("pyproject.toml",),
        runtime_deps=specs,
        resolved_requirements=reqs,
        is_provisionable=True,
        has_external_dependencies=bool(reqs),
    )


class _FakeDownloadRunner:
    def __init__(
        self,
        *,
        exit_code: int = 0,
        stdout: str = "",
        stderr: str = "",
        timed_out: bool = False,
        create_files: tuple[str, ...] = ("pytest-8.3.5-py3-none-any.whl",),
        raise_error: Exception | None = None,
    ) -> None:
        self.exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr
        self.timed_out = timed_out
        self.create_files = create_files
        self.raise_error = raise_error
        self.calls: list[dict[str, object]] = []

    def download(
        self,
        *,
        manifest_dir: Path,
        staging_wheels_dir: Path,
        proxy_url: str,
        settings: DependencyProvisioningSettings,
    ) -> tuple[int, str, str, bool]:
        req_text = (manifest_dir / "resolved-requirements.txt").read_text(encoding="utf-8")
        self.calls.append({
            "manifest_files": sorted(p.name for p in manifest_dir.iterdir()),
            "req_text": req_text,
            "proxy_url": proxy_url,
            "staging_wheels_dir": staging_wheels_dir,
        })
        if self.raise_error is not None:
            raise self.raise_error
        if self.exit_code == 0 and not self.timed_out:
            for fname in self.create_files:
                dest = staging_wheels_dir / fname
                dest.write_bytes(b"wheel-bytes")
                os.chmod(dest, 0o444)
        return self.exit_code, self.stdout, self.stderr, self.timed_out


def test_1_docker_wheel_downloader_args_and_security_controls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ALLOW_DEPENDENCY_NETWORK_PROVISIONING", raising=False)
    manifest_dir = tmp_path / "manifests"
    wheels_dir = tmp_path / "wheels"
    manifest_dir.mkdir()
    wheels_dir.mkdir()

    dl = DockerWheelDownloader()

    # Disabled by default -> rejected
    with pytest.raises(ValueError, match="disabled"):
        dl.build_download_args(
            container_name="dl-off",
            manifest_dir=manifest_dir,
            staging_wheels_dir=wheels_dir,
            proxy_url="http://host.docker.internal:18080",
            settings=DependencyProvisioningSettings(cache_root=tmp_path / "cache"),
        )

    # Non-PyPI index URL -> rejected
    with pytest.raises(ValueError, match="pypi.org"):
        dl.build_download_args(
            container_name="dl-evil-idx",
            manifest_dir=manifest_dir,
            staging_wheels_dir=wheels_dir,
            proxy_url="http://host.docker.internal:18080",
            settings=DependencyProvisioningSettings(
                cache_root=tmp_path / "cache",
                allow_network_provisioning=True,
                allowed_index_url="https://evil.example.com/simple",
            ),
        )

    # Valid hardened args
    settings = DependencyProvisioningSettings(
        cache_root=tmp_path / "cache",
        allow_network_provisioning=True,
    )
    args = dl.build_download_args(
        container_name="dl-ok",
        network_name="repofixer-dl-net-test",
        manifest_dir=manifest_dir,
        staging_wheels_dir=wheels_dir,
        proxy_url="http://repofixer-proxy-test:8888",
        settings=settings,
    )
    joined = " ".join(args)
    assert "--network repofixer-dl-net-test" in joined
    assert "--network bridge" not in joined
    assert "--add-host" not in args
    assert "--read-only" in args
    assert "--cap-drop ALL" in joined
    assert "--security-opt no-new-privileges:true" in joined
    assert "--user 65534:65534" in joined
    assert "--only-binary=:all:" in args
    assert "--index-url https://pypi.org/simple" in joined
    assert "--extra-index-url" not in args
    assert "--trusted-host" not in args
    assert "HTTPS_PROXY=http://repofixer-proxy-test:8888" in args
    assert "HTTP_PROXY=http://repofixer-proxy-test:8888" in args
    assert f"{manifest_dir.resolve()}:/manifests:ro" in args
    assert f"{wheels_dir.resolve()}:/wheels:rw" in args
    assert "/workspace" not in joined

    # Proxy container args also enforce full hardening and zero volume mounts
    proxy_args = dl.build_proxy_args(
        container_name="proxy-ok",
        network_name="repofixer-dl-net-test",
        settings=settings,
    )
    proxy_joined = " ".join(proxy_args)
    assert "--network repofixer-dl-net-test" in proxy_joined
    assert "--read-only" in proxy_args
    assert "--cap-drop ALL" in proxy_joined
    assert "--security-opt no-new-privileges:true" in proxy_joined
    assert "--user 65534:65534" in proxy_joined
    assert "-v" not in proxy_args


def test_2_allowlisting_egress_proxy_blocks_non_pypi_lan_and_metadata() -> None:
    def _public_dns(host: str, port: int, type=0):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("151.101.0.223", port))]

    def _private_dns(host: str, port: int, type=0):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", port))]

    assert is_allowed_egress_target("pypi.org", 443, resolver=_public_dns)[0] is True
    assert is_allowed_egress_target("files.pythonhosted.org", 443, resolver=_public_dns)[0] is True

    # Non-PyPI domains, non-443 ports, raw IPs, and DNS rebinding to link-local/private IPs are blocked
    for host, port, res_fn in (
        ("github.com", 443, _public_dns),
        ("generativelanguage.googleapis.com", 443, _public_dns),
        ("evil.example.com", 443, _public_dns),
        ("pypi.org", 80, _public_dns),
        ("169.254.169.254", 443, _public_dns),
        ("127.0.0.1", 443, _public_dns),
        ("10.0.0.1", 443, _public_dns),
        ("pypi.org", 443, _private_dns),
    ):
        ok, _, _ = is_allowed_egress_target(host, port, resolver=res_fn)
        assert ok is False, f"Expected egress block for {host}:{port}"

    # Live local proxy test: reject plain HTTP and non-PyPI CONNECT with 403 Forbidden
    with AllowlistingEgressProxy() as proxy:
        for req_bytes in (
            b"GET http://pypi.org/simple/ HTTP/1.1\r\nHost: pypi.org\r\n\r\n",
            b"CONNECT github.com:443 HTTP/1.1\r\nHost: github.com:443\r\n\r\n",
            b"CONNECT 169.254.169.254:443 HTTP/1.1\r\nHost: 169.254.169.254:443\r\n\r\n",
        ):
            with socket.create_connection(("127.0.0.1", proxy.port), timeout=5) as sock:
                sock.sendall(req_bytes)
                resp = sock.recv(1024)
            assert b"403 Forbidden" in resp


def test_3_isolated_wheel_downloader_outcomes_and_cleanup(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"

    # 1. Disabled by default -> network_provisioning_disabled
    dl_off = IsolatedWheelDownloader(
        settings=DependencyProvisioningSettings(cache_root=cache_root, allow_network_provisioning=False),
        runner=_FakeDownloadRunner(),
    )
    res_off = dl_off.download(_parsed(("pytest==8.3.5",)))
    assert res_off.status == "failed"
    assert res_off.error_code == "network_provisioning_disabled"

    # 2. Invalid / conflicting / unsupported manifests
    settings_on = DependencyProvisioningSettings(cache_root=cache_root, allow_network_provisioning=True)
    dl_on = IsolatedWheelDownloader(settings=settings_on, runner=_FakeDownloadRunner())

    res_mal = dl_on.download(
        ParsedDependencyManifest(
            unsupported_diagnostics=(ManifestDiagnostic(code="malformed_manifest", severity="blocking", message="bad"),),
            is_provisionable=False,
        )
    )
    assert res_mal.error_code == "invalid_manifest"

    res_conf = dl_on.download(
        ParsedDependencyManifest(
            conflicts=(ManifestDiagnostic(code="dependency_conflict", severity="blocking", message="conflict"),),
            is_provisionable=False,
        )
    )
    assert res_conf.error_code == "dependency_conflict"

    # 3. Successful binary wheel download with canonicalized manifest
    fake_ok = _FakeDownloadRunner(create_files=("pytest-8.3.5-py3-none-any.whl", "pluggy-1.5.0-py3-none-any.whl"))
    dl_ok = IsolatedWheelDownloader(settings=settings_on, runner=fake_ok)
    res_ok = dl_ok.download(_parsed(("Pytest == 8.3.5",)))
    assert res_ok.status == "downloaded"
    assert res_ok.error_code == "none"
    assert len(res_ok.wheel_paths) == 2
    assert fake_ok.calls[0]["manifest_files"] == ["resolved-requirements.txt"]
    assert fake_ok.calls[0]["req_text"] == "pytest==8.3.5\n"
    assert not list(cache_root.glob(".dl-manifest-*"))
    assert res_ok.staging_dir is not None
    shutil.rmtree(res_ok.staging_dir)

    # 4. No compatible wheel -> no_compatible_wheel + staging cleaned
    dl_nowheel = IsolatedWheelDownloader(
        settings=settings_on,
        runner=_FakeDownloadRunner(exit_code=1, stderr="ERROR: No matching distribution found for pkg==1.0"),
    )
    res_nw = dl_nowheel.download(_parsed(("pkg==1.0",)))
    assert res_nw.status == "failed"
    assert res_nw.error_code == "no_compatible_wheel"
    assert not list(cache_root.glob(".dl-wheels-*"))

    # 5. Non-wheel artifact (sdist) rejected -> wheel_verification_failed + staging cleaned
    dl_sdist = IsolatedWheelDownloader(
        settings=settings_on,
        runner=_FakeDownloadRunner(create_files=("pkg-1.0.tar.gz",)),
    )
    res_sd = dl_sdist.download(_parsed(("pkg==1.0",)))
    assert res_sd.status == "failed"
    assert res_sd.error_code == "wheel_verification_failed"
    assert not list(cache_root.glob(".dl-wheels-*"))

    # 6. Timeout and exception cleanup
    dl_to = IsolatedWheelDownloader(
        settings=settings_on,
        runner=_FakeDownloadRunner(exit_code=124, timed_out=True),
    )
    res_to = dl_to.download(_parsed(("pkg==1.0",)))
    assert res_to.error_code == "provisioning_timeout"
    assert not list(cache_root.glob(".dl-*"))

    dl_exc = IsolatedWheelDownloader(
        settings=settings_on,
        runner=_FakeDownloadRunner(raise_error=RuntimeError("boom")),
    )
    with pytest.raises(RuntimeError, match="boom"):
        dl_exc.download(_parsed(("pkg==1.0",)))
    assert not list(cache_root.glob(".dl-*"))


@pytest.mark.docker
def test_4_real_docker_internal_network_pypi_download_and_bypass_block(tmp_path: Path) -> None:
    import subprocess
    from uuid import uuid4
    from app.core.config import INTERNAL_ENV_CACHE_BASE

    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        pytest.skip("Docker daemon is not running")

    cache_root = INTERNAL_ENV_CACHE_BASE / f"dl-real-{uuid4().hex[:8]}"
    cache_root.mkdir(parents=True, exist_ok=True)
    try:
        settings = DependencyProvisioningSettings(
            cache_root=cache_root,
            allow_network_provisioning=True,
            timeout_seconds=60,
        )
        downloader = IsolatedWheelDownloader(settings=settings, runner=DockerWheelDownloader())
        res = downloader.download(_parsed(("six==1.17.0",)))
        assert res.status == "downloaded", (
            f"status={res.status} error_code={res.error_code} message={res.message}"
        )
        assert res.error_code == "none", (
            f"status={res.status} error_code={res.error_code} message={res.message}"
        )
        assert any(p.name.startswith("six-") and p.name.endswith(".whl") for p in res.wheel_paths)

        # Sdist-only package on PyPI (docopt==0.6.2) must return no_compatible_wheel
        res_sdist_only = downloader.download(_parsed(("docopt==0.6.2",)))
        assert res_sdist_only.status == "failed"
        assert res_sdist_only.error_code == "no_compatible_wheel"

        # Verify direct egress bypass & unauthorized proxy targets are blocked in the internal network
        net = f"repofixer-dl-verify-{uuid4().hex[:8]}"
        proxy = f"repofixer-proxy-verify-{uuid4().hex[:8]}"
        dl = DockerWheelDownloader()
        try:
            subprocess.run(["docker", "network", "create", "--internal", net], check=True, capture_output=True)
            subprocess.run(dl.build_proxy_args(container_name=proxy, network_name=net, settings=settings), check=True, capture_output=True)
            subprocess.run(["docker", "network", "connect", "bridge", proxy], check=True, capture_output=True)
            probe_cmd = [
                "docker", "run", "--rm", "--network", net,
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true", "--user", "65534:65534",
                settings.builder_image, "python3", "-c",
                (
                    "import socket, urllib.request\n"
                    "for h, p in (('1.1.1.1', 443), ('169.254.169.254', 80), ('pypi.org', 443)):\n"
                    "    try:\n"
                    "        socket.create_connection((h, p), timeout=2)\n"
                    "        raise AssertionError(f'direct connect succeeded: {h}:{p}')\n"
                    "    except OSError:\n"
                    "        pass\n"
                    f"for target in ('github.com:443', '169.254.169.254:443'):\n"
                    f"    s = socket.create_connection(('{proxy}', 8888), timeout=3)\n"
                    "    s.sendall(f'CONNECT {target} HTTP/1.1\\r\\nHost: {target}\\r\\n\\r\\n'.encode())\n"
                    "    resp = s.recv(512)\n"
                    "    s.close()\n"
                    "    assert b'403 Forbidden' in resp, resp\n"
                    "print('ALL_BYPASS_AND_UNAUTHORIZED_BLOCKED')\n"
                ),
            ]
            proc = subprocess.run(probe_cmd, check=True, capture_output=True, text=True, timeout=30)
            assert "ALL_BYPASS_AND_UNAUTHORIZED_BLOCKED" in proc.stdout
        finally:
            subprocess.run(["docker", "rm", "-f", proxy], capture_output=True)
            subprocess.run(["docker", "network", "rm", net], capture_output=True)
    finally:
        shutil.rmtree(cache_root, ignore_errors=True)


def test_5_staging_permission_restoration_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import stat
    from app.execution import wheel_downloader as wd_mod

    class _RecordingRunner:
        def __init__(self, *, succeed: bool, wheel_mode: int = 0o444) -> None:
            self.succeed = succeed
            self.wheel_mode = wheel_mode
            self.observed_mode: int | None = None
            self.in_runner = False

        def download(self, *, manifest_dir: Path, staging_wheels_dir: Path, proxy_url: str, settings: DependencyProvisioningSettings) -> tuple[int, str, str, bool]:
            self.in_runner = True
            try:
                self.observed_mode = stat.S_IMODE(staging_wheels_dir.stat().st_mode)
                if self.succeed:
                    whl = staging_wheels_dir / "six-1.17.0-py2.py3-none-any.whl"
                    whl.write_bytes(b"wheel-bytes")
                    os.chmod(whl, self.wheel_mode)
                    return 0, "ok", "", False
                return 1, "", "boom", False
            finally:
                self.in_runner = False

    cache_root = tmp_path / "cache"
    settings = DependencyProvisioningSettings(cache_root=cache_root, allow_network_provisioning=True)

    # Confirm the host does not call os.chmod on container-owned wheel files.
    real_chmod = os.chmod
    host_chmod_targets: list[Path] = []
    active_runner: _RecordingRunner | None = None

    def _tracking_chmod(target: Path | str, mode: int) -> None:
        if active_runner is None or not active_runner.in_runner:
            host_chmod_targets.append(Path(target))
        real_chmod(target, mode)

    monkeypatch.setattr(os, "chmod", _tracking_chmod)

    ok_runner = _RecordingRunner(succeed=True, wheel_mode=0o444)
    active_runner = ok_runner
    ok_res = IsolatedWheelDownloader(settings=settings, runner=ok_runner).download(_parsed(("six==1.17.0",)))
    assert ok_res.status == "downloaded"
    assert ok_runner.observed_mode == 0o777
    assert ok_res.staging_dir is not None
    assert stat.S_IMODE(ok_res.staging_dir.stat().st_mode) == 0o755
    assert stat.S_IMODE(ok_res.wheel_paths[0].stat().st_mode) == 0o444
    assert ok_res.wheel_paths[0].read_bytes() == b"wheel-bytes"
    assert ok_res.wheel_paths[0] not in host_chmod_targets
    assert stat.S_IMODE(cache_root.stat().st_mode) != 0o777

    # Writable wheel artifacts must be rejected with wheel_verification_failed and staging cleaned up.
    writable_runner = _RecordingRunner(succeed=True, wheel_mode=0o666)
    active_runner = writable_runner
    writable_res = IsolatedWheelDownloader(settings=settings, runner=writable_runner).download(_parsed(("six==1.17.0",)))
    assert writable_res.status == "failed"
    assert writable_res.error_code == "wheel_verification_failed"
    assert "unsafe writable permissions" in writable_res.message

    # On Linux, even owner-writable 0o644 must be rejected.
    monkeypatch.setattr(wd_mod.sys, "platform", "linux")
    linux_writable_runner = _RecordingRunner(succeed=True, wheel_mode=0o644)
    active_runner = linux_writable_runner
    linux_writable_res = IsolatedWheelDownloader(settings=settings, runner=linux_writable_runner).download(_parsed(("six==1.17.0",)))
    assert linux_writable_res.status == "failed"
    assert linux_writable_res.error_code == "wheel_verification_failed"
    assert "unsafe writable permissions" in linux_writable_res.message

    fail_runner = _RecordingRunner(succeed=False)
    active_runner = fail_runner
    fail_res = IsolatedWheelDownloader(settings=settings, runner=fail_runner).download(_parsed(("six==1.17.0",)))
    assert fail_res.status == "failed"
    assert fail_runner.observed_mode == 0o777
    assert all(p == ok_res.staging_dir for p in cache_root.glob(".dl-wheels-*"))


def test_6_proxy_readiness_failure_and_dns_502_distinction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import socket
    import subprocess
    from app.execution import wheel_downloader as wd_mod

    # 1. Verify _CONTAINER_PROXY_SCRIPT distinguishes policy 403 from transient DNS 502.
    ns: dict[str, object] = {}
    proxy_code = wd_mod._CONTAINER_PROXY_SCRIPT.replace('srv = Srv(("0.0.0.0", 8888), Handler)\nsys.stdout.write("PROXY_READY\\n")\nsys.stdout.flush()\nsrv.serve_forever()', "")
    exec(compile(proxy_code, "<proxy_script>", "exec"), ns)
    resolve_allowed = ns["resolve_allowed"]
    assert resolve_allowed("example.com", 443) == (None, 403)
    assert resolve_allowed("pypi.org", 80) == (None, 403)
    assert resolve_allowed("127.0.0.1", 443) == (None, 403)

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: (_ for _ in ()).throw(OSError("temporary DNS failure")))
    assert resolve_allowed("pypi.org", 443) == (None, 502)

    # 2. Verify DockerWheelDownloader fails fast with diagnostics and cleans up when proxy exits early.
    commands: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(cmd)
        if cmd[:2] == ["docker", "logs"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="proxy bind failed")
        if cmd[:2] == ["docker", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="false\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(wd_mod.subprocess, "run", _fake_run)
    dl = DockerWheelDownloader()
    manifest_dir = tmp_path / "m"
    staging_dir = tmp_path / "s"
    manifest_dir.mkdir()
    staging_dir.mkdir()
    rc, _, stderr, timed_out = dl.download(
        manifest_dir=manifest_dir,
        staging_wheels_dir=staging_dir,
        proxy_url="http://unused:8888",
        settings=DependencyProvisioningSettings(cache_root=tmp_path / "c", allow_network_provisioning=True),
    )
    assert rc == 125
    assert timed_out is False
    assert "exited before becoming ready" in stderr
    assert "proxy bind failed" in stderr
    assert any(c[:3] == ["docker", "rm", "-f"] for c in commands)
    assert any(c[:3] == ["docker", "network", "rm"] for c in commands)
