from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    data_dir: Path = Path("data")
    database_url: str = ""
    immich_base_url: str = ""
    immich_api_key: str = ""
    photo_utc_offset_minutes: int = Field(default=0, ge=-720, le=840)
    static_dir: Path = Path("static")
    host: str = "0.0.0.0"
    port: int = 8000
    worker_enabled: bool = True
    scanner_backend: Literal["sane", "fake"] = "sane"
    models_dir: Path | None = None
    retouch_execution: Literal["cpu", "openvino"] = "cpu"
    retouch_openvino_device: str = "CPU"
    resolution_dpi: int = Field(default=300, ge=50, le=4800)
    scan_format: Literal["tiff", "png"] = "tiff"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    def resolved_models_dir(self) -> Path:
        if self.models_dir is not None:
            return self.models_dir
        return self.data_dir / "models"

    def sqlite_url(self) -> str:
        if self.database_url:
            return self.database_url
        return "sqlite:///" + str((self.data_dir / "immich-scanner.db").resolve())


@lru_cache
def get_settings() -> Settings:
    return Settings()
