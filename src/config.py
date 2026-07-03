"""Shared runtime configuration for Conclave."""

import os
from dataclasses import dataclass
from typing import List

from dotenv import load_dotenv

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PAYG_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
CHINA_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
TOKEN_PLAN_BASE_URL = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"


@dataclass(frozen=True)
class DashScopeConfig:
    api_key: str
    base_url: str
    warnings: List[str]

    @property
    def api_key_configured(self) -> bool:
        return bool(self.api_key)


def load_project_env() -> str:
    """Load .env from the project root, falling back to python-dotenv defaults."""
    env_path = os.path.join(PROJECT_ROOT, ".env")
    if os.path.exists(env_path):
        load_dotenv(dotenv_path=env_path)
        return env_path
    load_dotenv()
    return ""


def get_dashscope_config() -> DashScopeConfig:
    """Return API configuration and warnings for common Qwen Cloud key/URL mismatches."""
    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    base_url = os.getenv("DASHSCOPE_BASE_URL", PAYG_BASE_URL).strip() or PAYG_BASE_URL

    warnings: List[str] = []
    is_token_plan_key = api_key.startswith("sk-sp-")
    is_token_plan_url = "token-plan" in base_url

    if api_key:
        if is_token_plan_key and not is_token_plan_url:
            warnings.append(
                "DASHSCOPE_API_KEY looks like a Token Plan key (sk-sp-), but "
                "DASHSCOPE_BASE_URL is not the Token Plan endpoint."
            )
        elif not is_token_plan_key and is_token_plan_url:
            warnings.append(
                "DASHSCOPE_BASE_URL is the Token Plan endpoint, but "
                "DASHSCOPE_API_KEY does not look like a Token Plan key."
            )

    return DashScopeConfig(api_key=api_key, base_url=base_url, warnings=warnings)


def mask_secret(value: str) -> str:
    if not value:
        return ""
    return value[:4] + "..." + value[-4:] if len(value) > 8 else "***"


def data_path(path: str) -> str:
    """Resolve mutable runtime files, optionally under CONCLAVE_DATA_DIR."""
    if os.path.isabs(path):
        return path
    base = os.getenv("CONCLAVE_DATA_DIR", "").strip() or PROJECT_ROOT
    return os.path.join(base, path)


def seed_path(path: str) -> str:
    """Resolve seed files from data dir when supplied there, otherwise from the repo."""
    if os.path.isabs(path):
        return path
    configured_data_dir = os.getenv("CONCLAVE_DATA_DIR", "").strip()
    if configured_data_dir:
        candidate = os.path.join(configured_data_dir, path)
        if os.path.exists(candidate):
            return candidate
    return os.path.join(PROJECT_ROOT, path)


def model_name(env_var: str, default: str) -> str:
    return os.getenv(env_var, default).strip() or default
