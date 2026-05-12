"""Validate environment configuration without printing secret values."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlparse


SECRET_PATTERNS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "DSN", "URL")
OPAQUE_SECRET_PATTERNS = ("KEY", "TOKEN", "SECRET", "PASSWORD")
OPENAI_KEYS = ("OPENAI_API_KEY",)
LLM_PROVIDER_KEYS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "FIREWORKS_API_KEY",
)
REQUIRED_CHROMA = ("CHROMA_PERSIST_DIRECTORY", "CHROMA_COLLECTION_NAME")
REQUIRED_FASTAPI = ("API_HOST", "API_PORT")
TEST_DISABLED_VALUES = {"false", "0", "no", "off", ""}


def main() -> int:
    """Run environment checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--compose-file", default="docker-compose.yml")
    parser.add_argument("--docker", action="store_true")
    args = parser.parse_args()

    env_path = Path(args.env_file)
    compose_path = Path(args.compose_file)
    env = {**os.environ, **load_dotenv(env_path)}
    if args.docker:
        env = {**env, **load_compose_app_environment(compose_path)}

    errors: list[str] = []
    warnings: list[str] = []

    print(f"Checking {env_path} ({'docker' if args.docker else 'local'} mode)")
    print_loaded_keys(env_path, env)

    validate_llm(env, errors, warnings)
    validate_langsmith(env, errors, warnings)
    validate_postgres(env, args.docker, errors)
    validate_redis(env, args.docker, errors)
    validate_required(env, REQUIRED_CHROMA, "ChromaDB", errors)
    validate_required(env, REQUIRED_FASTAPI, "FastAPI", errors)
    validate_compose(compose_path, errors, warnings)
    validate_gitignore(errors, warnings)

    print("\nSummary")
    for warning in warnings:
        print(f"WARNING: {warning}")
    for error in errors:
        print(f"ERROR: {error}")

    if errors:
        print(f"FAILED: {len(errors)} issue(s) found")
        return 1

    print("OK: environment configuration looks valid")
    return 0


def load_dotenv(path: Path) -> dict[str, str]:
    """Load simple KEY=VALUE dotenv files."""
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line.removeprefix("export ").strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = unquote(value.strip())
    return values


def unquote(value: str) -> str:
    """Remove simple surrounding dotenv quotes."""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def print_loaded_keys(path: Path, env: dict[str, str]) -> None:
    """Print relevant keys with masked values."""
    if not path.exists():
        print(f"WARNING: {path} does not exist")
        return
    loaded = load_dotenv(path)
    for key in sorted(loaded):
        print(f"  {key}={mask_value(key, env.get(key, ''))}")


def mask_value(key: str, value: str) -> str:
    """Mask sensitive values and summarize non-sensitive values."""
    if value == "":
        return "<empty>"
    if any(pattern in key.upper() for pattern in OPAQUE_SECRET_PATTERNS):
        return "<set:masked>"
    if any(pattern in key.upper() for pattern in SECRET_PATTERNS):
        if len(value) <= 8:
            return "***"
        return f"{value[:4]}...{value[-4:]}"
    return value


def validate_llm(env: dict[str, str], errors: list[str], warnings: list[str]) -> None:
    """Validate LLM/OpenAI provider variables."""
    provider = env.get("MODEL_PROVIDER", "").lower()
    if provider == "openai":
        validate_required(env, OPENAI_KEYS, "OpenAI", errors)
    elif provider in {"anthropic", "fireworks"}:
        key = f"{provider.upper()}_API_KEY"
        validate_required(env, (key,), provider.title(), errors)
    elif provider in {"", "test"}:
        if not any(env.get(key) for key in LLM_PROVIDER_KEYS):
            errors.append(
                "No LLM API key found. Set OPENAI_API_KEY, ANTHROPIC_API_KEY, or FIREWORKS_API_KEY."
            )
    else:
        warnings.append(f"Unknown MODEL_PROVIDER={provider!r}; cannot infer required API key")

    if not env.get("MODEL_NAME"):
        warnings.append("MODEL_NAME is not set; graph defaults may be used instead")
    if not env.get("EMBEDDING_MODEL"):
        warnings.append("EMBEDDING_MODEL is not set; graph defaults may be used instead")


def validate_langsmith(
    env: dict[str, str], errors: list[str], warnings: list[str]
) -> None:
    """Validate LangSmith optional tracing consistency."""
    tracing = truthy(env.get("LANGSMITH_TRACING")) or truthy(
        env.get("LANGCHAIN_TRACING_V2")
    )
    if tracing:
        if not (env.get("LANGSMITH_API_KEY") or env.get("LANGCHAIN_API_KEY")):
            errors.append(
                "LangSmith tracing is enabled but LANGSMITH_API_KEY/LANGCHAIN_API_KEY is missing"
            )
        if not env.get("LANGSMITH_PROJECT"):
            errors.append("LangSmith tracing is enabled but LANGSMITH_PROJECT is missing")
    elif env.get("LANGSMITH_API_KEY") or env.get("LANGCHAIN_API_KEY"):
        warnings.append("LangSmith API key is set but tracing is disabled")


def validate_postgres(env: dict[str, str], docker: bool, errors: list[str]) -> None:
    """Validate PostgreSQL variables and URL host."""
    if env.get("DATABASE_URL"):
        parsed = validate_url("DATABASE_URL", env["DATABASE_URL"], {"postgresql"}, errors)
        if parsed and docker and parsed.hostname != "postgres":
            errors.append("Inside Docker, DATABASE_URL must use host 'postgres'")
    else:
        validate_required(
            env,
            ("POSTGRES_HOST", "POSTGRES_PORT", "POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD"),
            "PostgreSQL",
            errors,
        )
        if docker and env.get("POSTGRES_HOST") != "postgres":
            errors.append("Inside Docker, POSTGRES_HOST must be 'postgres'")

    if env.get("LANGGRAPH_CHECKPOINT_POSTGRES_DSN"):
        parsed = validate_url(
            "LANGGRAPH_CHECKPOINT_POSTGRES_DSN",
            env["LANGGRAPH_CHECKPOINT_POSTGRES_DSN"],
            {"postgresql"},
            errors,
        )
        if parsed and docker and parsed.hostname != "postgres":
            errors.append(
                "Inside Docker, LANGGRAPH_CHECKPOINT_POSTGRES_DSN must use host 'postgres'"
            )


def validate_redis(env: dict[str, str], docker: bool, errors: list[str]) -> None:
    """Validate Redis variables and URL host."""
    if env.get("REDIS_URL"):
        parsed = validate_url("REDIS_URL", env["REDIS_URL"], {"redis", "rediss"}, errors)
        if parsed and docker and parsed.hostname != "redis":
            errors.append("Inside Docker, REDIS_URL must use host 'redis'")
    else:
        validate_required(env, ("REDIS_HOST", "REDIS_PORT", "REDIS_DB"), "Redis", errors)
        if docker and env.get("REDIS_HOST") != "redis":
            errors.append("Inside Docker, REDIS_HOST must be 'redis'")


def validate_required(
    env: dict[str, str], keys: tuple[str, ...], label: str, errors: list[str]
) -> None:
    """Validate required variables exist and are non-empty."""
    missing = [key for key in keys if not env.get(key)]
    if missing:
        errors.append(f"{label} missing required variable(s): {', '.join(missing)}")


def validate_url(
    name: str, value: str, schemes: set[str], errors: list[str]
) -> object | None:
    """Validate a URL and return its parsed form."""
    parsed = urlparse(value)
    if parsed.scheme not in schemes or not parsed.hostname:
        errors.append(f"{name} must be a valid {sorted(schemes)} URL")
        return None
    return parsed


def validate_compose(
    path: Path, errors: list[str], warnings: list[str]
) -> None:
    """Validate docker-compose app env wiring and container hostnames."""
    if not path.exists():
        warnings.append("docker-compose.yml not found")
        return
    text = path.read_text()
    app_block = extract_service_block(text, "app")
    if not app_block:
        errors.append("docker-compose.yml does not define an app service")
        return
    if "env_file:" not in app_block and "environment:" not in app_block:
        errors.append("docker-compose app service must pass env vars via env_file or environment")
    if "localhost" in app_block and re.search(r"(POSTGRES|DATABASE|REDIS).*localhost", app_block):
        errors.append("docker-compose app service uses localhost for PostgreSQL or Redis")
    if "postgres" not in app_block:
        warnings.append("docker-compose app service does not visibly reference host 'postgres'")
    if "redis" not in app_block:
        warnings.append("docker-compose app service does not visibly reference host 'redis'")


def load_compose_app_environment(path: Path) -> dict[str, str]:
    """Load simple KEY: VALUE entries from the compose app environment block."""
    if not path.exists():
        return {}
    app_block = extract_service_block(path.read_text(), "app")
    environment = extract_nested_block(app_block, "environment")
    values: dict[str, str] = {}
    for line in environment.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and value:
            values[key] = value
    return values


def extract_nested_block(text: str, key: str) -> str:
    """Extract a simple nested compose mapping block."""
    match = re.search(rf"^    {re.escape(key)}:\n", text, flags=re.MULTILINE)
    if not match:
        return ""
    start = match.end()
    next_match = re.search(r"^    [A-Za-z0-9_-]+:\n", text[start:], flags=re.MULTILINE)
    if not next_match:
        return text[start:]
    return text[start : start + next_match.start()]


def extract_service_block(text: str, service_name: str) -> str:
    """Extract a simple top-level service block from docker-compose text."""
    match = re.search(rf"^  {re.escape(service_name)}:\n", text, flags=re.MULTILINE)
    if not match:
        return ""
    start = match.start()
    next_match = re.search(r"^  [A-Za-z0-9_-]+:\n", text[match.end() :], flags=re.MULTILINE)
    if not next_match:
        return text[start:]
    return text[start : match.end() + next_match.start()]


def validate_gitignore(errors: list[str], warnings: list[str]) -> None:
    """Validate dotenv git ignore policy."""
    gitignore = Path(".gitignore")
    if not gitignore.exists():
        errors.append(".gitignore is missing")
        return
    lines = {line.strip() for line in gitignore.read_text().splitlines()}
    if ".env" not in lines:
        errors.append(".env is not ignored by .gitignore")
    if ".env.example" in lines:
        errors.append(".env.example is ignored; it should be committed")
    if not Path(".env.example").exists():
        warnings.append(".env.example is missing")


def truthy(value: str | None) -> bool:
    """Return whether a dotenv boolean is truthy."""
    return (value or "").strip().lower() not in TEST_DISABLED_VALUES


if __name__ == "__main__":
    sys.exit(main())
