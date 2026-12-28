"""Configuration shared by Milestone 1 services."""

from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _validate_env_dir(raw: str, *, env_name: str, reject_tmp: bool = False) -> Path:
    candidate = Path(raw.strip()).expanduser()
    if not candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{env_name} must be an absolute path without traversal")
    if candidate.is_symlink():
        raise ValueError(f"{env_name} must not be a symlink")
    if candidate == Path("/Volumes") or candidate.is_relative_to(Path("/Volumes")):
        raise ValueError(f"{env_name} cannot reside on external /Volumes storage")
    if reject_tmp:
        tmp_roots = [Path("/private/tmp"), Path("/tmp"), Path(tempfile.gettempdir())]
        for blocked in tmp_roots:
            if candidate == blocked or candidate.is_relative_to(blocked):
                raise ValueError(f"{env_name} cannot reside in temporary directory '{blocked}'")
    return candidate


def resolve_state_dir(platform_name: str | None = None) -> Path:
    """Resolve persistent state root (REPOFIXER_STATE_DIR or platform default)."""
    raw = os.getenv("REPOFIXER_STATE_DIR", "").strip()
    if raw:
        return _validate_env_dir(raw, env_name="REPOFIXER_STATE_DIR", reject_tmp=True)
    plat = platform_name or sys.platform
    if plat == "darwin":
        return Path.home() / "Library" / "Application Support" / "repofixer"
    xdg_state = os.getenv("XDG_STATE_HOME", "").strip()
    base = Path(xdg_state).expanduser() if xdg_state else (Path.home() / ".local" / "state")
    return base / "repofixer"


def resolve_work_dir(platform_name: str | None = None) -> Path:
    """Resolve ephemeral internal work root (REPOFIXER_WORK_DIR or platform default)."""
    raw = os.getenv("REPOFIXER_WORK_DIR", "").strip()
    if raw:
        return _validate_env_dir(raw, env_name="REPOFIXER_WORK_DIR", reject_tmp=False)
    plat = platform_name or sys.platform
    if plat == "darwin":
        return Path("/private/tmp")
    return Path(tempfile.gettempdir())


def _system_blocked_host_paths() -> tuple[Path, ...]:
    """Return sensitive system directories (both raw and resolved) that may never be mounted."""
    raw = (
        Path("/"),
        Path("/Volumes"),
        Path("/var/run"),
        Path("/private/var/run"),
        Path("/run"),
        Path("/etc"),
        Path("/private/etc"),
    )
    resolved: list[Path] = []
    for p in raw:
        resolved.append(p)
        if p.exists():
            resolved.append(p.resolve())
    return tuple(dict.fromkeys(resolved))


def _resolve_github_actions_runner_temp() -> Path | None:
    """Return the validated RUNNER_TEMP root (<home>/work/_temp) when running in GitHub Actions."""
    if os.getenv("GITHUB_ACTIONS", "").strip().lower() != "true":
        return None
    raw = os.getenv("RUNNER_TEMP", "").strip()
    if not raw:
        return None
    candidate = Path(raw)
    if not candidate.is_absolute() or ".." in candidate.parts:
        return None
    if not candidate.exists() or not candidate.is_dir():
        return None
    lexical = Path(os.path.abspath(raw))
    current = lexical
    while True:
        if current.is_symlink():
            return None
        if current == current.parent:
            break
        current = current.parent
    resolved = candidate.resolve()
    if lexical != resolved:
        return None
    home_resolved = Path.home().resolve()
    system_blocked = (home_resolved, Path("/tmp"), Path("/private/tmp"), *_system_blocked_host_paths())
    for blocked in system_blocked:
        if resolved == blocked or (
            blocked not in (Path("/"), home_resolved) and resolved.is_relative_to(blocked)
        ):
            return None
    try:
        rel_parts = resolved.relative_to(home_resolved).parts
    except ValueError:
        return None
    if rel_parts != ("work", "_temp"):
        return None
    return resolved


def validate_safe_host_directory(
    path: Path,
    label: str,
    *,
    require_absolute_no_traversal: bool = False,
) -> Path:
    """Validate that a host directory mounted into Docker is non-symlink and non-sensitive.

    Note on TOCTOU: this performs path, symlink, and resolution checks before Docker
    invokes the bind mount. A privileged or local attacker with write access to an
    untrusted parent directory could still swap a component between validation and
    `docker run`; callers must ensure parent directories are trusted and isolated.
    """
    if require_absolute_no_traversal and (not path.is_absolute() or ".." in path.parts):
        raise ValueError(f"{label} must be an absolute path without traversal")
    if path.is_symlink() or not path.exists() or not path.is_dir():
        raise ValueError(f"{label} must be an existing non-symlink directory")

    runner_temp = _resolve_github_actions_runner_temp()
    lexical_is_runner_descendant = False
    if runner_temp is not None:
        lexical_path = Path(os.path.abspath(str(path)))
        if lexical_path != runner_temp and lexical_path.is_relative_to(runner_temp):
            current = lexical_path
            while current != runner_temp and current != current.parent:
                if current.is_symlink():
                    raise ValueError(f"{label} must be an existing non-symlink directory")
                current = current.parent
            lexical_is_runner_descendant = True

    resolved = path.resolve()
    if runner_temp is not None and resolved == runner_temp:
        raise ValueError(f"{label} cannot reference sensitive host directories or external volumes")
    is_runner_temp_descendant = (
        runner_temp is not None
        and lexical_is_runner_descendant
        and resolved != runner_temp
        and resolved.is_relative_to(runner_temp)
    )
    home_resolved = Path.home().resolve()
    forbidden = (home_resolved, *_system_blocked_host_paths())
    for blocked in forbidden:
        if blocked == home_resolved and is_runner_temp_descendant:
            continue
        if resolved == blocked or (blocked != Path("/") and resolved.is_relative_to(blocked)):
            raise ValueError(f"{label} cannot reference sensitive host directories or external volumes")
    return resolved


# These anchors are intentionally independent of arbitrary external mounts so
# repository workspaces stay on local/internal storage.
INTERNAL_STATE_BASE = resolve_state_dir()
INTERNAL_WORKSPACE_BASE = resolve_work_dir() / "repofixer-ingestion"
INTERNAL_EXECUTION_BASE = resolve_work_dir() / "repofixer-execution"
INTERNAL_PUBLICATION_BASE = resolve_work_dir() / "repofixer-publication"
INTERNAL_ENV_CACHE_BASE = resolve_work_dir() / "repofixer-env-cache"
INTERNAL_GIT_MIRROR_BASE = INTERNAL_STATE_BASE / "git-mirrors"
DEFAULT_PINNED_PYTHON_IMAGE = (
    "python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016"
)
TRUSTED_DOCKER_REPOSITORIES = frozenset(
    {"python", "docker.io/library/python", "repofixer-python-test"}
)
_PINNED_IMAGE_RE = re.compile(
    r"^(?P<repo>[a-z0-9._/-]+)(?::(?P<tag>[A-Za-z0-9_.-]+))?@sha256:(?P<digest>[0-9a-f]{64})$"
)


def validate_trusted_docker_image(value: str) -> str:
    """Require an allowlisted repository pinned to an immutable sha256 digest."""
    stripped = value.strip()
    if not stripped or any(ch.isspace() for ch in stripped):
        raise ValueError("docker image must be a non-empty identifier without whitespace")
    match = _PINNED_IMAGE_RE.fullmatch(stripped)
    if not match:
        raise ValueError("docker image must be pinned with an @sha256:<64-hex> digest")
    repo = match.group("repo")
    if repo not in TRUSTED_DOCKER_REPOSITORIES:
        raise ValueError(f"docker image repository '{repo}' is not in the trusted allowlist")
    return stripped


def _resolved_internal_workspace_base() -> Path:
    """Resolve the approved internal workspace anchor before comparisons."""
    return INTERNAL_WORKSPACE_BASE.resolve()


def _nearest_existing_ancestor(path: Path) -> Path:
    candidate = path
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate


def _validate_internal_root(value: Path, base: Path) -> Path:
    """Allow configuration only below the resolved, internal workspace anchor."""
    if not value.is_absolute():
        raise ValueError("workspace_root must be an absolute path")
    resolved = value.resolve()
    approved_base = base.resolve()
    try:
        resolved.relative_to(approved_base)
    except ValueError as error:
        raise ValueError("workspace_root must resolve below the approved internal workspace base") from error

    # Resolve and compare the device of an existing ancestor before creating it.
    # This detects mount/symlink changes where the path text still looks safe.
    anchor_device = os.stat(_nearest_existing_ancestor(approved_base)).st_dev
    root_device = os.stat(_nearest_existing_ancestor(resolved)).st_dev
    if root_device != anchor_device:
        raise ValueError("workspace_root must be on the approved internal filesystem")
    return resolved


def _validate_internal_workspace_root(value: Path) -> Path:
    return _validate_internal_root(value, resolve_work_dir() / "repofixer-ingestion")


def _default_workspace_root() -> Path:
    """Return the approved internal workspace anchor."""
    return _validate_internal_workspace_root(resolve_work_dir() / "repofixer-ingestion")


def _default_execution_root() -> Path:
    """Return the approved internal execution anchor."""
    base = resolve_work_dir() / "repofixer-execution"
    return _validate_internal_root(base, base)


def _default_state_db_path() -> Path:
    """Return the persistent internal SQLite state path outside temp directories."""
    return resolve_state_dir().resolve() / "repofixer.db"


def _validate_internal_state_db(value: Path) -> Path:
    """Ensure state database path is absolute, non-symlink, internal, and non-temporary."""
    if not value.is_absolute() or ".." in value.parts:
        raise ValueError("db_path must be an absolute path without traversal")
    if value.is_symlink():
        raise ValueError("db_path must not be a symlink")
    resolved_parent = value.parent.resolve()
    resolved_db = resolved_parent / value.name
    if resolved_db.is_symlink():
        raise ValueError("db_path must not be a symlink")
    for blocked in (Path("/Volumes"), Path("/private/tmp"), Path("/tmp")):
        if resolved_parent == blocked or resolved_parent.is_relative_to(blocked):
            raise ValueError(f"db_path cannot reside in '{blocked}'")
    anchor_path = Path("/") if sys.platform == "darwin" else resolve_state_dir()
    anchor_device = os.stat(_nearest_existing_ancestor(anchor_path)).st_dev
    target_device = os.stat(_nearest_existing_ancestor(resolved_parent)).st_dev
    if target_device != anchor_device:
        raise ValueError("db_path must be on the approved internal filesystem")
    return resolved_db


def _default_publication_root() -> Path:
    """Return the approved internal publication workspace anchor."""
    base = resolve_work_dir() / "repofixer-publication"
    return _validate_internal_root(base, base)


def _default_env_cache_root() -> Path:
    """Return the approved internal environment cache anchor."""
    base = resolve_work_dir() / "repofixer-env-cache"
    return _validate_internal_root(base, base)


def _default_mirror_root() -> Path:
    """Return the approved internal bare Git mirror root."""
    state_base = resolve_state_dir()
    return _validate_internal_root(state_base / "git-mirrors", state_base)


class IngestionSettings(BaseModel):
    """Settings for isolated repository acquisition workspaces."""

    model_config = ConfigDict(frozen=True)

    workspace_root: Path = Field(default_factory=_default_workspace_root)
    mirror_root: Path | None = Field(default_factory=_default_mirror_root)

    @field_validator("workspace_root")
    @classmethod
    def workspace_root_must_be_absolute(cls, value: Path) -> Path:
        return _validate_internal_workspace_root(value)

    @field_validator("mirror_root")
    @classmethod
    def mirror_root_must_be_internal(cls, value: Path | None) -> Path | None:
        if value is None:
            return None
        return _validate_internal_root(value, resolve_state_dir())


class FileSelectionSettings(BaseModel):
    """Settings that make Python source selection deterministic."""

    model_config = ConfigDict(frozen=True)

    max_file_size_bytes: int = Field(default=1_000_000, gt=0)


def resolve_execution_docker_image(raw: str | None = None) -> str:
    """Resolve EXECUTION_DOCKER_IMAGE safely; defaults to DEFAULT_PINNED_PYTHON_IMAGE."""
    candidate = os.getenv("EXECUTION_DOCKER_IMAGE", "") if raw is None else raw
    value = candidate.strip()
    if not value:
        return DEFAULT_PINNED_PYTHON_IMAGE
    return validate_trusted_docker_image(value)


class ExecutionSettings(BaseModel):
    """Settings for isolated Milestone 4 execution workspaces and Docker limits."""

    model_config = ConfigDict(frozen=True)

    workspace_root: Path = Field(default_factory=_default_execution_root)
    docker_image: str = Field(default_factory=resolve_execution_docker_image, min_length=1)
    cpus: float = Field(default=1.0, gt=0.0, le=4.0)
    memory_mb: int = Field(default=512, ge=128, le=2048)
    pids_limit: int = Field(default=64, ge=16, le=256)
    timeout_seconds: int = Field(default=120, ge=5, le=600)
    tmpfs_size_mb: int = Field(default=64, ge=16, le=512)
    max_output_bytes: int = Field(default=65_536, ge=1024, le=1_048_576)

    @field_validator("workspace_root")
    @classmethod
    def execution_root_must_be_internal(cls, value: Path) -> Path:
        return _validate_internal_root(value, resolve_work_dir() / "repofixer-execution")

    @field_validator("docker_image")
    @classmethod
    def docker_image_must_be_trusted_and_pinned(cls, value: str) -> str:
        return validate_trusted_docker_image(value)


class DependencyProvisioningSettings(BaseModel):
    """Settings for isolated Python dependency provisioning and internal APFS caching."""

    model_config = ConfigDict(frozen=True)

    cache_root: Path = Field(default_factory=_default_env_cache_root)
    builder_image: str = Field(default_factory=resolve_execution_docker_image, min_length=1)
    allow_network_provisioning: bool = Field(
        default_factory=lambda: os.getenv("ALLOW_DEPENDENCY_NETWORK_PROVISIONING", "").strip().lower() == "true"
    )
    trusted_wheelhouse_path: Path | None = None
    allowed_index_url: str = "https://pypi.org/simple"
    cpus: float = Field(default=1.0, gt=0.0, le=4.0)
    memory_mb: int = Field(default=1024, ge=256, le=2048)
    pids_limit: int = Field(default=64, ge=16, le=256)
    timeout_seconds: int = Field(default=180, ge=10, le=600)
    tmpfs_size_mb: int = Field(default=64, ge=16, le=512)
    max_cache_bytes: int = Field(default=2_000_000_000, ge=1_000_000)
    max_cache_entries: int = Field(default=32, ge=1, le=256)

    @field_validator("cache_root")
    @classmethod
    def cache_root_must_be_internal(cls, value: Path) -> Path:
        if not value.is_absolute() or ".." in value.parts:
            raise ValueError("cache_root must be an absolute path without traversal")
        if value.is_symlink():
            raise ValueError("cache_root cannot be a symlink")
        resolved = value.resolve()
        if resolved == Path("/Volumes") or resolved.is_relative_to(Path("/Volumes")):
            raise ValueError("cache_root cannot reside on external /Volumes storage")
        anchor = _nearest_existing_ancestor(resolve_work_dir() / "repofixer-env-cache")
        target = _nearest_existing_ancestor(resolved)
        if os.stat(anchor).st_dev != os.stat(target).st_dev:
            raise ValueError("cache_root must reside on internal APFS storage")
        return resolved

    @field_validator("builder_image")
    @classmethod
    def builder_image_must_be_trusted(cls, value: str) -> str:
        return validate_trusted_docker_image(value)


class ApprovalSettings(BaseModel):
    """Settings for persistent human approval state on internal APFS storage."""

    model_config = ConfigDict(frozen=True)

    db_path: Path = Field(default_factory=_default_state_db_path)
    approval_ttl_seconds: int = Field(default=3600, ge=60, le=604_800)

    @field_validator("db_path")
    @classmethod
    def db_path_must_be_internal(cls, value: Path) -> Path:
        return _validate_internal_state_db(value)


class GitHubSettings(BaseModel):
    """Settings for least-privilege GitHub pull request integration."""

    model_config = ConfigDict(frozen=True)

    api_base_url: str = "https://api.github.com"
    token_env_var: str = "GITHUB_TOKEN"
    timeout_seconds: int = Field(default=30, ge=5, le=120)
    publication_root: Path = Field(default_factory=_default_publication_root)

    @field_validator("publication_root")
    @classmethod
    def publication_root_must_be_internal(cls, value: Path) -> Path:
        return _validate_internal_root(value, resolve_work_dir() / "repofixer-publication")


class IndexingSettings(BaseModel):
    """Settings for bounded repository indexing and Qdrant persistence."""

    model_config = ConfigDict(frozen=True)

    qdrant_url: str = Field(default="http://127.0.0.1:6333")
    qdrant_collection: str = Field(default="repofixer_code", min_length=1)
    qdrant_timeout_seconds: float = Field(default=10.0, gt=0.0, le=120.0)
    max_active_jobs: int = Field(default=1, ge=1, le=2)
    max_pending_jobs: int = Field(default=8, ge=1, le=64)
    lease_ttl_seconds: int = Field(default=120, ge=10, le=600)
    heartbeat_interval_seconds: float = Field(default=30.0, gt=0.1, le=120.0)


class ApiSettings(BaseModel):
    """Settings for the local-only FastAPI HTTP boundary."""

    model_config = ConfigDict(frozen=True)

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1024, le=65535)
    allowed_origins: tuple[str, ...] = ("http://localhost:3000", "http://127.0.0.1:3000")
    max_request_bytes: int = Field(default=16_384, ge=1024, le=1_048_576)
    api_token_env_var: str = "REPOFIXER_API_TOKEN"


class EmbeddingQuotaSettings(BaseModel):
    """Application-level safety caps below Gemini Free Tier limits (100 RPM, 30k TPM, 1k RPD)."""

    model_config = ConfigDict(frozen=True)

    max_requests_per_minute: int = Field(default=80, ge=1, le=100)
    max_tokens_per_minute: int = Field(default=24_000, ge=1, le=30_000)
    max_requests_per_day: int = Field(default=800, ge=1, le=1_000)
    chars_per_token_estimate: int = Field(default=3, ge=1, le=10)


PatchStrategy = Literal["diff", "edits"]


def resolve_patch_strategy(raw: str | None = None) -> PatchStrategy:
    """Resolve PATCH_STRATEGY ('diff' | 'edits') safely; default is 'diff'."""
    candidate = os.getenv("PATCH_STRATEGY", "") if raw is None else raw
    value = candidate.strip()
    if not value:
        return "diff"
    if value == "diff":
        return "diff"
    if value == "edits":
        return "edits"
    raise ValueError(f"invalid PATCH_STRATEGY {value!r}; expected 'diff' or 'edits'")


class AgentGenerationSettings(BaseModel):
    """Bounded settings for intelligent patch generation; external generation is off by default."""

    model_config = ConfigDict(frozen=True)

    model_name: str = Field(default="gemini-2.5-flash", min_length=1)
    max_attempts: int = Field(default=3, ge=1, le=3)
    max_context_chars: int = Field(default=24_000, ge=1_000, le=100_000)
    max_prompt_tokens_estimate: int = Field(default=12_000, ge=500, le=50_000)
    max_active_runs: int = Field(default=1, ge=1, le=2)
    max_pending_runs: int = Field(default=8, ge=1, le=64)
    allow_external_code_generation: bool = False
    patch_strategy: PatchStrategy = Field(default_factory=resolve_patch_strategy)


class GenerationQuotaSettings(BaseModel):
    """Independent application-level safety caps for Gemini patch-generation calls."""

    model_config = ConfigDict(frozen=True)

    max_requests_per_minute: int = Field(default=15, ge=1, le=100)
    max_tokens_per_minute: int = Field(default=100_000, ge=1_000, le=1_000_000)
    max_requests_per_day: int = Field(default=250, ge=1, le=1_500)


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


class GitHubAppSettings(BaseModel):
    """Settings for per-user GitHub App OAuth and installation token authentication."""

    model_config = ConfigDict(frozen=True)

    app_id: str = Field(default_factory=lambda: os.getenv("GITHUB_APP_ID", "").strip())
    client_id: str = Field(default_factory=lambda: os.getenv("GITHUB_APP_CLIENT_ID", "").strip())
    client_secret: str = Field(default_factory=lambda: os.getenv("GITHUB_APP_CLIENT_SECRET", "").strip())
    private_key_pem: str = Field(default_factory=lambda: os.getenv("GITHUB_APP_PRIVATE_KEY", "").strip())
    app_slug: str = Field(default_factory=lambda: os.getenv("GITHUB_APP_SLUG", "").strip())
    webhook_secret: str = Field(default_factory=lambda: os.getenv("GITHUB_APP_WEBHOOK_SECRET", "").strip())
    callback_url: str = Field(
        default_factory=lambda: os.getenv("GITHUB_APP_CALLBACK_URL", "http://localhost:3000/api/auth/github/callback").strip()
    )
    install_callback_url: str = Field(
        default_factory=lambda: os.getenv(
            "GITHUB_APP_INSTALL_CALLBACK_URL",
            "http://localhost:3000/api/auth/github/install/callback",
        ).strip()
    )
    github_web_base_url: str = Field(
        default_factory=lambda: os.getenv("GITHUB_WEB_BASE_URL", "https://github.com").strip().rstrip("/")
    )
    api_base_url: str = Field(
        default_factory=lambda: os.getenv("GITHUB_API_BASE_URL", "https://api.github.com").strip().rstrip("/")
    )
    timeout_seconds: int = Field(default=30, ge=5, le=120)

    @property
    def is_configured(self) -> bool:
        return bool(self.app_id and self.client_id and self.client_secret and self.private_key_pem)

    def resolved_private_key_pem(self) -> str:
        """Normalize escaped newlines in env-stored PEM keys without logging."""
        return self.private_key_pem.replace("\\n", "\n")


class AuthSessionSettings(BaseModel):
    """Multi-tenant session, encryption, and explicit local developer mode settings."""

    model_config = ConfigDict(frozen=True)

    environment: Literal["development", "production"] = Field(
        default_factory=lambda: (
            "production"
            if os.getenv("REPOFIXER_ENV", "").strip().lower() == "production"
            else "development"
        )
    )
    app_base_url: str = Field(
        default_factory=lambda: os.getenv("APP_BASE_URL", "http://localhost:3000").strip().rstrip("/")
    )
    session_secret: str = Field(default_factory=lambda: os.getenv("APP_SESSION_SECRET", "").strip())
    encryption_key: str = Field(default_factory=lambda: os.getenv("APP_ENCRYPTION_KEY", "").strip())
    session_cookie_name: str = "repofixer_session"
    session_ttl_seconds: int = Field(default=86_400, ge=300, le=604_800)
    oauth_state_ttl_seconds: int = Field(default=600, ge=60, le=1_800)
    allow_local_dev_auth: bool = Field(
        default_factory=lambda: (
            False
            if os.getenv("REPOFIXER_ENV", "").strip().lower() == "production"
            else _env_flag("ALLOW_LOCAL_DEV_AUTH", True)
        )
    )
    allow_global_github_token_fallback: bool = Field(
        default_factory=lambda: (
            False
            if os.getenv("REPOFIXER_ENV", "").strip().lower() == "production"
            else _env_flag("ALLOW_GLOBAL_GITHUB_TOKEN_FALLBACK", False)
        )
    )
    legacy_dev_user_id: str = "local-dev-operator"

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def cookie_secure(self) -> bool:
        return self.app_base_url.lower().startswith("https://")

    @model_validator(mode="after")
    def _validate_production_secrets(self) -> AuthSessionSettings:
        if not self.is_production:
            return self
        for env_name, val in (
            ("APP_SESSION_SECRET", self.session_secret),
            ("APP_ENCRYPTION_KEY", self.encryption_key),
        ):
            stripped = val.strip()
            if not stripped:
                raise ValueError(f"{env_name} is required when REPOFIXER_ENV=production")
            if stripped.lower().startswith("replace-with-"):
                raise ValueError(f"{env_name} must not use a placeholder value in production")
            if len(stripped.encode("utf-8")) < 32:
                raise ValueError(f"{env_name} must be at least 32 bytes in production")
        return self


DEFAULT_BACKEND_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def load_backend_dotenv(env_path: Path | None = None) -> bool:
    """Load backend/.env into os.environ without overwriting existing variables.

    Returns True if a regular .env file was found and parsed, False otherwise.
    Never logs or returns secret values.
    """
    target = env_path if env_path is not None else DEFAULT_BACKEND_ENV_PATH
    if not target.exists() or target.is_symlink() or not target.is_file():
        return False
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not _ENV_KEY_RE.fullmatch(key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)
    return True
