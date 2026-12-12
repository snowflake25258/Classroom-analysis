# -*- coding: utf-8 -*-
"""读取 .env 中的密钥和接口配置。

安全约定：
1. 密钥只从环境变量 / .env 读取，绝不写死在业务代码里；
2. 日志、异常和打印结果中都不输出密钥；
3. `.env` 已加入 .gitignore，提交代码前不要把它带上。

优先级：
    已经存在的环境变量 > .env 文件 > Settings 里的默认值
这样可以方便地在 CI、服务器或 PyCharm Run Configuration 中覆盖 .env。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def load_dotenv(path: Optional[Path] = None, *, override: bool = False) -> Optional[Path]:
    """加载简单的 KEY=VALUE 格式 .env 文件。

    不依赖 python-dotenv，避免为了几行配置额外安装依赖。

    查找顺序：
    1. 调用方显式传入的 path；
    2. 当前模块（config.py）所在目录的 .env；
    3. 当前工作目录的 .env。

    找到第一个存在的文件后立即加载并返回，不会合并多个 .env。

    支持的写法：
        KEY=value
        KEY="value with spaces"
        KEY='value'
        export KEY=value
        # 注释行

    参数：
        path: 可选的 .env 路径。
        override: 为 True 时覆盖已存在的环境变量；默认 False，
            即“真实环境变量优先”，避免 .env 意外覆盖服务器配置。

    返回：
        实际加载的 .env 路径；一个都没找到时返回 None。
    """
    candidates = []
    if path is not None:
        candidates.append(Path(path).expanduser())
    candidates.append(Path(__file__).resolve().parent / ".env")
    candidates.append(Path.cwd() / ".env")

    for candidate in candidates:
        if not candidate.is_file():
            continue

        # utf-8-sig 可以兼容 Windows 记事本保存时带 BOM 的 UTF-8 文件
        for raw_line in candidate.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()

            # 跳过空行和注释
            if not line or line.startswith("#") or "=" not in line:
                continue

            # 兼容 shell 风格的 export KEY=value
            if line.startswith("export "):
                line = line[7:].lstrip()

            # 只按第一个 = 分割，允许 value 本身包含 =
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")

            # 默认不覆盖已有的真实环境变量
            if key and (override or key not in os.environ):
                os.environ[key] = value

        return candidate

    return None


@dataclass
class Settings:
    """两套语音服务的配置集合。

    字段默认值为空字符串，表示“没配置”；require_* 方法会在真正调用
    对应服务前给出明确的缺失提示。
    """

    iflytek_app_id: str = ""          # 讯飞开放平台 APPID
    iflytek_secret_key: str = ""      # 讯飞开放平台 SecretKey（用于 HMAC 签名）
    iflytek_base_url: str = "https://raasr.xfyun.cn/v2/api"
    dashscope_api_key: str = ""       # 阿里云百炼 Workspace API Key
    dashscope_base_url: str = ""      # 阿里云百炼 OpenAI 兼容模式 base_url
    qwen_asr_model: str = "qwen3-asr-flash"

    @classmethod
    def load(cls) -> "Settings":
        """加载 .env 并从环境变量构造 Settings。

        每次调用都会重新读取环境变量，方便测试时用 monkeypatch 修改。
        """
        load_dotenv()
        return cls(
            iflytek_app_id=os.getenv("IFLYTEK_APP_ID", "").strip(),
            iflytek_secret_key=os.getenv("IFLYTEK_SECRET_KEY", "").strip(),
            iflytek_base_url=os.getenv(
                "IFLYTEK_BASE_URL", "https://raasr.xfyun.cn/v2/api"
            ).strip(),
            dashscope_api_key=os.getenv("DASHSCOPE_API_KEY", "").strip(),
            dashscope_base_url=os.getenv("DASHSCOPE_BASE_URL", "").strip(),
            qwen_asr_model=os.getenv("QWEN_ASR_MODEL", "qwen3-asr-flash").strip(),
        )

    def require_iflytek(self) -> None:
        """在调用讯飞前检查必需配置，缺失时给出可操作的提示。"""
        if not self.iflytek_app_id or not self.iflytek_secret_key:
            raise RuntimeError(
                "缺少讯飞配置：请在 .env 中填写 IFLYTEK_APP_ID 和 IFLYTEK_SECRET_KEY"
            )

    def require_dashscope(self) -> None:
        """在调用阿里云前检查必需配置，缺失时给出可操作的提示。"""
        if not self.dashscope_api_key or not self.dashscope_base_url:
            raise RuntimeError(
                "缺少阿里云百炼配置：请在 .env 中填写 DASHSCOPE_API_KEY 和 "
                "DASHSCOPE_BASE_URL"
            )
