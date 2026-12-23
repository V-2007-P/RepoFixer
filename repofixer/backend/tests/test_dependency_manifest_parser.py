"""Focused unit tests for Milestone 2A PythonDependencyManifestParser and conflict engine."""

from __future__ import annotations

import json
from pathlib import Path

from app.execution.dependencies import (
    PythonDependencyManifestParser,
    TargetPlatformProfile,
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_1_requirements_txt_and_includes_with_group_separation(tmp_path: Path) -> None:
    _write(tmp_path / "requirements-base.txt", "# comment\nnumpy>=1.26.0 # inline\n")
    _write(tmp_path / "requirements.txt", "-r requirements-base.txt\nFlask[async]==3.0.0\n")
    _write(tmp_path / "requirements-test.txt", "pytest>=8.0\n")
    _write(tmp_path / "requirements-dev.txt", "ruff==0.9.0\n")

    parsed = PythonDependencyManifestParser().parse(tmp_path)

    assert parsed.is_provisionable is True
    assert parsed.has_external_dependencies is True
    assert [d.normalized_name for d in parsed.runtime_deps] == ["numpy", "flask"]
    assert parsed.runtime_deps[1].extras == ("async",)
    assert [d.normalized_name for d in parsed.test_deps] == ["pytest"]
    assert [d.normalized_name for d in parsed.dev_deps] == ["ruff"]
    assert "ruff==0.9.0" not in parsed.resolved_requirements
    assert "flask[async]==3.0.0" in parsed.resolved_requirements
    assert "pytest>=8.0" in parsed.resolved_requirements


def test_2_pyproject_and_setup_cfg_separation_and_python_version(tmp_path: Path) -> None:
    _write(
        tmp_path / "pyproject.toml",
        (
            "[project]\n"
            'name = "sample"\n'
            'requires-python = ">=3.11"\n'
            'dependencies = ["httpx>=0.27"]\n'
            "[project.optional-dependencies]\n"
            'test = ["pytest>=8.0"]\n'
            'docs = ["mkdocs>=1.6"]\n'
        ),
    )
    _write(
        tmp_path / "setup.cfg",
        "[options]\ninstall_requires =\n    pydantic>=2.0\n[options.extras_require]\ntests =\n    pytest-cov>=5.0\n",
    )

    parsed = PythonDependencyManifestParser().parse(tmp_path)
    assert parsed.is_provisionable is True
    assert parsed.requires_python == ">=3.11"
    assert {d.normalized_name for d in parsed.runtime_deps} == {"httpx", "pydantic"}
    assert {d.normalized_name for d in parsed.test_deps} == {"pytest", "pytest-cov"}
    assert {d.normalized_name for d in parsed.dev_deps} == {"mkdocs"}

    # Incompatible requires-python -> blocking diagnostic
    _write(tmp_path / "pyproject.toml", '[project]\nname = "sample"\nrequires-python = ">=3.13"\ndependencies = []\n')
    incompat = PythonDependencyManifestParser().parse(tmp_path, target_platform=TargetPlatformProfile(python_version="3.12"))
    assert incompat.is_provisionable is False
    assert any(d.code == "incompatible_python_version" for d in incompat.unsupported_diagnostics)


def test_3_setup_py_ast_only_never_executes_and_flags_dynamic(tmp_path: Path) -> None:
    marker = tmp_path / "executed.txt"
    _write(
        tmp_path / "setup.py",
        (
            "from setuptools import setup\n"
            f"open({str(marker)!r}, 'w').write('RAN')\n"
            "setup(\n"
            "    name='pkg',\n"
            "    install_requires=['numpy>=1.26'],\n"
            "    extras_require={'test': ['pytest>=8.0'], 'lint': ['mypy']},\n"
            ")\n"
        ),
    )

    parsed = PythonDependencyManifestParser().parse(tmp_path)
    assert not marker.exists()
    assert parsed.is_provisionable is True
    assert [d.normalized_name for d in parsed.runtime_deps] == ["numpy"]
    assert [d.normalized_name for d in parsed.test_deps] == ["pytest"]
    assert [d.normalized_name for d in parsed.dev_deps] == ["mypy"]

    # Dynamic setup.py expression -> explicit blocking diagnostic, still never executed
    _write(
        tmp_path / "setup.py",
        (
            "from setuptools import setup\n"
            f"open({str(marker)!r}, 'w').write('RAN')\n"
            "setup(name='pkg', install_requires=[x.strip() for x in open('reqs.txt')])\n"
        ),
    )
    dynamic = PythonDependencyManifestParser().parse(tmp_path)
    assert not marker.exists()
    assert dynamic.is_provisionable is False
    assert any(d.code == "dynamic_setup_py" for d in dynamic.unsupported_diagnostics)


def test_4_uv_lock_graph_traversal_excludes_unused_and_applies_markers(tmp_path: Path) -> None:
    _write(
        tmp_path / "pyproject.toml",
        (
            '[project]\nname = "myproj"\n'
            'dependencies = ["httpx>=0.27"]\n'
            '[project.optional-dependencies]\n'
            'test = ["pytest>=8.0"]\n'
            'docs = ["sphinx>=7.0"]\n'
        ),
    )
    _write(
        tmp_path / "uv.lock",
        (
            '[[package]]\nname = "myproj"\nversion = "0.1.0"\nsource = { virtual = "." }\n'
            'dependencies = [{ name = "httpx" }, { name = "pywin32", marker = "sys_platform == \'win32\'" }]\n'
            '[package.optional-dependencies]\n'
            'test = [{ name = "pytest" }]\n'
            'docs = [{ name = "sphinx" }]\n\n'
            '[[package]]\nname = "httpx"\nversion = "0.27.2"\n'
            'dependencies = [{ name = "anyio" }]\n'
            'wheels = [{ url = "https://files.pythonhosted.org/httpx.whl", hash = "sha256:aaaa" }]\n\n'
            '[[package]]\nname = "anyio"\nversion = "4.6.0"\n\n'
            '[[package]]\nname = "pytest"\nversion = "8.3.5"\n\n'
            '[[package]]\nname = "sphinx"\nversion = "7.4.0"\n\n'
            '[[package]]\nname = "pywin32"\nversion = "306"\n'
        ),
    )

    parsed = PythonDependencyManifestParser().parse(tmp_path)
    assert parsed.is_provisionable is True
    rt_names = {d.normalized_name for d in parsed.runtime_deps}
    test_names = {d.normalized_name for d in parsed.test_deps}
    assert rt_names == {"httpx", "anyio"}
    assert test_names == {"pytest"}
    assert "sphinx" not in rt_names | test_names
    assert "pywin32" not in rt_names | test_names
    assert parsed.runtime_deps[0].hashes == ("sha256:aaaa",)


def test_5_poetry_lock_traversal_and_stale_lockfile_detection(tmp_path: Path) -> None:
    _write(
        tmp_path / "pyproject.toml",
        (
            '[tool.poetry]\nname = "app"\n'
            '[tool.poetry.dependencies]\npython = "^3.12"\nflask = "^3.0"\n'
            '[tool.poetry.group.test.dependencies]\npytest = "^8.0"\n'
            '[tool.poetry.group.lint.dependencies]\nblack = "^24.0"\n'
        ),
    )
    _write(
        tmp_path / "poetry.lock",
        (
            '[[package]]\nname = "flask"\nversion = "3.0.3"\ngroups = ["main"]\n'
            '[package.dependencies]\nwerkzeug = ">=3.0"\n\n'
            '[[package]]\nname = "werkzeug"\nversion = "3.0.4"\ngroups = ["main"]\n\n'
            '[[package]]\nname = "pytest"\nversion = "8.3.4"\ngroups = ["test"]\n\n'
            '[[package]]\nname = "black"\nversion = "24.8.0"\ngroups = ["lint"]\n'
        ),
    )

    parsed = PythonDependencyManifestParser().parse(tmp_path)
    assert parsed.is_provisionable is True
    assert {d.normalized_name for d in parsed.runtime_deps} == {"flask", "werkzeug"}
    assert {d.normalized_name for d in parsed.test_deps} == {"pytest"}
    assert "black==24.8.0" not in parsed.resolved_requirements

    # Stale poetry.lock when pyproject adds numpy
    _write(
        tmp_path / "pyproject.toml",
        (
            '[tool.poetry]\nname = "app"\n'
            '[tool.poetry.dependencies]\npython = "^3.12"\nflask = "^3.0"\nnumpy = "^1.26"\n'
        ),
    )
    stale = PythonDependencyManifestParser().parse(tmp_path)
    assert stale.is_provisionable is False
    assert any(c.code == "stale_lockfile" and "numpy" in c.message for c in stale.conflicts)


def test_6_pipfile_lock_develop_rule_and_stale_check(tmp_path: Path) -> None:
    _write(tmp_path / "Pipfile", '[packages]\nrequests = "*"\n[dev-packages]\ncustom-test-runner = "*"\n')
    _write(
        tmp_path / "Pipfile.lock",
        json.dumps({
            "default": {"requests": {"version": "==2.32.3", "hashes": ["sha256:1111"]}},
            "develop": {
                "custom-test-runner": {"version": "==1.2.0"},
                "helper-lib": {"version": "==0.4.0"},
            },
        }),
    )

    with_tests = PythonDependencyManifestParser().parse(tmp_path, include_test_deps=True)
    assert with_tests.is_provisionable is True
    assert [d.normalized_name for d in with_tests.runtime_deps] == ["requests"]
    # Complete develop section included when test deps are required
    assert {d.normalized_name for d in with_tests.test_deps} == {"custom-test-runner", "helper-lib"}

    without_tests = PythonDependencyManifestParser().parse(tmp_path, include_test_deps=False)
    assert without_tests.test_deps == ()


def test_7_conflicts_vcs_local_editable_private_index_and_malformed(tmp_path: Path) -> None:
    # Conflicting standalone manifests
    _write(tmp_path / "requirements.txt", "numpy==1.26.4\n")
    _write(tmp_path / "pyproject.toml", '[project]\nname = "x"\ndependencies = ["numpy>=2.0.0"]\n')
    conflict = PythonDependencyManifestParser().parse(tmp_path)
    assert conflict.is_provisionable is False
    assert any(c.code == "dependency_conflict" for c in conflict.conflicts)

    # VCS, local path, editable, and private index rejection
    bad_dir = tmp_path / "bad_sources"
    _write(
        bad_dir / "requirements.txt",
        (
            "--extra-index-url https://private.corp/simple\n"
            "-e .\n"
            "git+https://github.com/org/repo.git@main#egg=repo\n"
            "./local_pkg\n"
        ),
    )
    bad = PythonDependencyManifestParser().parse(bad_dir)
    assert bad.is_provisionable is False
    assert len(bad.unsupported_diagnostics) == 4
    assert all(d.code == "unsupported_dependency_source" for d in bad.unsupported_diagnostics)

    # Malformed TOML / JSON
    mal_dir = tmp_path / "malformed"
    _write(mal_dir / "pyproject.toml", "[project\nbroken = ")
    _write(mal_dir / "Pipfile.lock", "{invalid json")
    mal = PythonDependencyManifestParser().parse(mal_dir)
    assert mal.is_provisionable is False
    assert len(mal.unsupported_diagnostics) == 2
    assert all(d.code == "malformed_manifest" for d in mal.unsupported_diagnostics)


def test_8_pep440_compatible_release_strict_bounds_wildcards_and_invalid(tmp_path: Path) -> None:
    parser = PythonDependencyManifestParser()

    # ~=1.4.2 (>=1.4.2,<1.5) vs ==2.0.0 -> conflict
    d1 = tmp_path / "compat_conflict"
    _write(d1 / "requirements.txt", "pkg~=1.4.2\n")
    _write(d1 / "pyproject.toml", '[project]\nname="x"\ndependencies=["pkg==2.0.0"]\n')
    r1 = parser.parse(d1)
    assert r1.is_provisionable is False
    assert any(c.code == "dependency_conflict" for c in r1.conflicts)

    # ~=1.4.2 vs ==1.4.5 -> compatible
    d2 = tmp_path / "compat_ok"
    _write(d2 / "requirements.txt", "pkg~=1.4.2\n")
    _write(d2 / "pyproject.toml", '[project]\nname="x"\ndependencies=["pkg==1.4.5"]\n')
    assert parser.parse(d2).is_provisionable is True

    # Disjoint strict boundaries: >=2.0 vs <2.0 and >2.0 vs <=2.0
    d3 = tmp_path / "strict_bound_1"
    _write(d3 / "requirements.txt", "pkg>=2.0\n")
    _write(d3 / "pyproject.toml", '[project]\nname="x"\ndependencies=["pkg<2.0"]\n')
    assert any(c.code == "dependency_conflict" for c in parser.parse(d3).conflicts)

    d4 = tmp_path / "strict_bound_2"
    _write(d4 / "requirements.txt", "pkg>2.0\n")
    _write(d4 / "pyproject.toml", '[project]\nname="x"\ndependencies=["pkg<=2.0"]\n')
    assert any(c.code == "dependency_conflict" for c in parser.parse(d4).conflicts)

    # Wildcard ==1.4.* vs ==1.4.2 (compatible) and ==1.4.* vs ==1.5.0 (conflict)
    d5 = tmp_path / "wildcard_ok"
    _write(d5 / "requirements.txt", "pkg==1.4.*\n")
    _write(d5 / "pyproject.toml", '[project]\nname="x"\ndependencies=["pkg==1.4.2"]\n')
    assert parser.parse(d5).is_provisionable is True

    d6 = tmp_path / "wildcard_conflict"
    _write(d6 / "requirements.txt", "pkg==1.4.*\n")
    _write(d6 / "pyproject.toml", '[project]\nname="x"\ndependencies=["pkg==1.5.0"]\n')
    assert any(c.code == "dependency_conflict" for c in parser.parse(d6).conflicts)

    # Invalid / unsupported PEP 440 specifier -> explicit unsupported_specifier
    d7 = tmp_path / "bad_spec"
    _write(d7 / "requirements.txt", "pkg??1.0\n")
    r7 = parser.parse(d7)
    assert r7.is_provisionable is False
    assert any(u.code == "unsupported_specifier" for u in r7.unsupported_diagnostics)


def test_9_multiple_versions_ambiguous_candidates_and_extras_in_lockfiles(tmp_path: Path) -> None:
    parser = PythonDependencyManifestParser()

    # Multi-version uv.lock disambiguated by platform marker + optional extra traversal
    uv_dir = tmp_path / "uv_multi"
    _write(
        uv_dir / "pyproject.toml",
        '[project]\nname = "app"\ndependencies = ["httpx[http2]>=0.27"]\n',
    )
    _write(
        uv_dir / "uv.lock",
        (
            '[[package]]\nname = "app"\nversion = "0.1.0"\nsource = { virtual = "." }\n'
            'dependencies = [{ name = "httpx", extra = "http2" }]\n\n'
            '[[package]]\nname = "httpx"\nversion = "0.27.2"\nmarker = "sys_platform == \'linux\'"\n'
            'dependencies = []\n'
            '[package.optional-dependencies]\n'
            'http2 = [{ name = "h2" }]\n\n'
            '[[package]]\nname = "httpx"\nversion = "0.26.0"\nmarker = "sys_platform == \'win32\'"\n'
            'dependencies = []\n\n'
            '[[package]]\nname = "h2"\nversion = "4.1.0"\n'
        ),
    )
    uv_ok = parser.parse(uv_dir)
    assert uv_ok.is_provisionable is True
    assert "httpx[http2]==0.27.2" in uv_ok.resolved_requirements
    assert "h2==4.1.0" in uv_ok.resolved_requirements

    # Ambiguous poetry.lock (two candidates matching same platform/group) -> unsupported_lockfile_feature
    ambig_dir = tmp_path / "poetry_ambig"
    _write(
        ambig_dir / "pyproject.toml",
        '[tool.poetry]\nname = "app"\n[tool.poetry.dependencies]\npython = "^3.12"\nnumpy = "^1.26"\n',
    )
    _write(
        ambig_dir / "poetry.lock",
        (
            '[[package]]\nname = "numpy"\nversion = "1.26.4"\ngroups = ["main"]\n\n'
            '[[package]]\nname = "numpy"\nversion = "2.1.0"\ngroups = ["main"]\n'
        ),
    )
    ambig = parser.parse(ambig_dir)
    assert ambig.is_provisionable is False
    assert any(u.code == "unsupported_lockfile_feature" and "Ambiguous" in u.message for u in ambig.unsupported_diagnostics)


def test_10_duplicate_extras_merging_and_marker_conflicts(tmp_path: Path) -> None:
    parser = PythonDependencyManifestParser()

    # Runtime + test declare same package with different extras & compatible bounds -> merged
    d1 = tmp_path / "merge_extras"
    _write(d1 / "requirements.txt", "httpx[http2]>=0.27\n")
    _write(d1 / "requirements-test.txt", "httpx[cli]<1.0\n")
    r1 = parser.parse(d1)
    assert r1.is_provisionable is True
    assert r1.resolved_requirements == ("httpx[cli,http2]>=0.27,<1.0",)

    # Contradictory markers on same package -> dependency_conflict
    d2 = tmp_path / "marker_conflict"
    _write(d2 / "requirements.txt", "pkg>=1.0; sys_platform == 'linux'\n")
    _write(d2 / "requirements-test.txt", "pkg>=1.0; python_version == '3.12'\n")
    r2 = parser.parse(d2)
    assert r2.is_provisionable is False
    assert any(c.code == "dependency_conflict" for c in r2.conflicts)


def test_11_requirements_include_normalization_cycles_and_depth_limit(tmp_path: Path) -> None:
    parser = PythonDependencyManifestParser()

    # Cycle via ./ and ../ normalization within repo root terminates cleanly without duplicating
    cyc = tmp_path / "cycle"
    _write(cyc / "requirements.txt", "-r ./sub/a.txt\n")
    _write(cyc / "sub" / "a.txt", "-r ../requirements.txt\nnumpy>=1.26\n")
    r_cyc = parser.parse(cyc)
    assert r_cyc.is_provisionable is True
    assert r_cyc.resolved_requirements == ("numpy>=1.26",)

    # Traversal escaping repo root is rejected
    esc = tmp_path / "escape"
    _write(esc / "requirements.txt", "-r ./sub/a.txt\n")
    _write(esc / "sub" / "a.txt", "-r ../../outside.txt\n")
    _write(tmp_path / "outside.txt", "evil==1.0\n")
    r_esc = parser.parse(esc)
    assert r_esc.is_provisionable is False
    assert any(u.code == "unsupported_dependency_source" for u in r_esc.unsupported_diagnostics)

    # Direct cycle in same directory via ./ terminates cleanly
    cyc2 = tmp_path / "cycle2"
    _write(cyc2 / "requirements.txt", "-r ./a.txt\n")
    _write(cyc2 / "a.txt", "-r ./requirements.txt\nnumpy>=1.26\n")
    r_cyc2 = parser.parse(cyc2)
    assert r_cyc2.is_provisionable is True
    assert r_cyc2.resolved_requirements == ("numpy>=1.26",)

    # Depth > 10 triggers explicit depth limit diagnostic
    deep = tmp_path / "deep"
    _write(deep / "requirements.txt", "-r r1.txt\n")
    for idx in range(1, 12):
        _write(deep / f"r{idx}.txt", f"-r r{idx + 1}.txt\n")
    _write(deep / "r12.txt", "numpy>=1.26\n")
    r_deep = parser.parse(deep)
    assert r_deep.is_provisionable is False
    assert any("depth" in u.message.lower() for u in r_deep.unsupported_diagnostics)
