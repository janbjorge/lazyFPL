from __future__ import annotations

import pathlib
import typing

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class _Env(BaseSettings):
    # extra="ignore": older .env files still set FPL_PROFILE and FPL_SESSIONID.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )
    backtrace: int = Field(
        alias="FPL_BACKTRACE",
        default=3,
        gt=0,
    )
    data: pathlib.Path = Field(
        alias="FPL_DATA",
        default=pathlib.Path.home() / ".cache" / "lazyfpl",
    )
    debug: bool = Field(
        alias="FPL_DEBUG",
        default=False,
    )
    lookahead: int = Field(
        alias="FPL_LOOKAHEAD",
        default=3,
        gt=0,
    )
    tabulate_format: str = Field(
        alias="FPL_TABULATE_FORMAT",
        default="tsv",
    )
    teamid: int | None = Field(
        alias="FPL_TEAMID",
        default=None,
    )


_env = _Env()
backtrace: typing.Final = _env.backtrace
data: typing.Final = _env.data
debug: typing.Final = _env.debug
lookahead: typing.Final = _env.lookahead
tabulate_format: typing.Final = _env.tabulate_format
teamid: typing.Final = _env.teamid
