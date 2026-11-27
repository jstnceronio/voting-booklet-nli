from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Apertus configuration, loaded only for NLI or dialogue commands."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    api_key: str
    base_url: str
    model: str


class SpeechSettings(BaseSettings):
    """LLMHub credentials for speech-only commands."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="LLMHUB_", extra="ignore")

    api_key: str = Field(min_length=1)
    base_url: str = "https://api.llmhub.infs.ai/v1"
