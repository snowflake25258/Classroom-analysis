# -*- coding: utf-8 -*-
"""语音转写（ASR）：阿里云百炼 Qwen-ASR 与讯飞录音文件转写。

两个类对外接口基本一致：
    result = QwenASR(...).transcribe("output/test_audio.mp3")
    print(result.text)

分工：
- video_audio.py 负责“视频 -> 音频文件”；
- 本模块只负责“音频文件 -> 文本”，不处理视频容器；
- 两个厂商的实现互不依赖，可以单独使用，也可以由 transcribe_file()
  根据 provider 参数选择。

阿里云：
    使用 OpenAI 兼容的 /chat/completions 接口，模型 qwen3-asr-flash。
    音频以 Data URI（base64）放在 input_audio 字段里。
    该接口对单次音频时长和 10MB 的 Base64 体积有限制，所以本模块会
    先用 FFmpeg 统一转成 16k/单声道/64k MP3，再按 chunk_seconds 切片。

讯飞：
    使用录音文件转写 LFASR v2 的 upload/getResult 两段式接口。
    先上传本地文件拿 orderId，再轮询结果；适合长音频，但账户必须有
    剩余转写时长。余额不足时接口返回 26625。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional, Union

import requests

from video_audio import (
    AudioFile,
    VideoAudioExtractor,
    _MIME_TYPES,
    find_ffmpeg,
    probe_media,
)

PathLike = Union[str, os.PathLike]

# 阿里云转写进度回调：(已完成段数, 总段数)
ProgressCallback = Callable[[int, int], None]


class ASRError(Exception):
    """语音转写相关的统一异常。

    网络错误、鉴权失败、余额不足、返回格式异常等都会包装成该异常，
    调用方只需捕获 ASRError 即可，不必关心底层是 requests 还是 JSON 错误。
    """


@dataclass
class ASRSegment:
    """一段转写结果（通常对应一个切片或一个 VAD 句子）。"""

    start: float  # 该段在原始音频中的开始时间（秒）
    end: float    # 该段在原始音频中的结束时间（秒）
    text: str     # 该段识别文本


@dataclass
class ASRResult:
    """一次完整转写的结果。

    属性：
        text: 拼接后的全文，段与段之间用换行分隔。
        provider: "aliyun" 或 "iflytek"。
        model: 实际使用的模型名。
        duration: 原始音频总时长（秒）。
        segments: ASRSegment 列表，含每段时间范围。
        usage: 厂商返回的计费/用量信息（不同厂商字段不同）。
    """

    text: str
    provider: str
    model: str
    duration: float
    segments: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)

    @property
    def char_count(self) -> int:
        """去掉换行和空格后的字符数，用于日志展示。"""
        return len(self.text.replace("\n", "").replace(" ", ""))

    def save(self, path: PathLike) -> Path:
        """把全文写成 UTF-8 文本文件，返回实际路径。"""
        output = Path(path).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(self.text, encoding="utf-8")
        return output

    def to_dict(self) -> dict:
        """转成可 JSON 序列化的字典，便于保存为 .json 结果文件。"""
        data = asdict(self)
        data["char_count"] = self.char_count
        return data


def _response_json(response: requests.Response, provider: str) -> dict:
    """把 HTTP 响应解析成 dict，失败时给出带厂商名的清晰错误。

    requests 的 response.json() 在响应不是 JSON 时会抛 ValueError；
    这里统一转换成 ASRError，避免上层看到难以理解的堆栈。
    """
    try:
        data = response.json()
    except ValueError:
        body = response.content.decode("utf-8", errors="replace")[:800]
        raise ASRError(f"{provider} 返回了非 JSON 响应（HTTP {response.status_code}）：{body}")
    if not isinstance(data, dict):
        raise ASRError(f"{provider} 返回格式异常：{data!r}")
    return data


def _extract_error_message(data: dict, fallback: str) -> str:
    """从不同厂商的错误 JSON 结构中提取可读的错误信息。

    阿里云通常是：
        {"error": {"message": "...", "code": "..."}}
    讯飞通常是：
        {"code": "26625", "descInfo": "..."}
    这里做兼容，取不到就返回 fallback（通常是响应原文的前几百字）。
    """
    error = data.get("error")
    if isinstance(error, dict):
        return str(error.get("message") or error.get("code") or fallback)
    if isinstance(error, str):
        return error
    return str(data.get("message") or data.get("descInfo") or fallback)


class QwenASR:
    """阿里云百炼 Qwen-ASR（OpenAI 兼容接口）。

    使用流程：
        1. 读取本地音频，用 FFmpeg 统一转成 16k/单声道/64k MP3；
        2. 按 chunk_seconds 切片，避免触发“音频过长”限制；
        3. 每片编码成 data:audio/mpeg;base64,...，POST 到
           {base_url}/chat/completions；
        4. 把各片文本按顺序拼接，保留每片的时间范围。

    参数：
        api_key: 阿里云百炼 API Key。
        base_url: OpenAI 兼容模式地址，通常以 /compatible-mode/v1 结尾。
        model: 模型名，默认 qwen3-asr-flash。
        language: 默认语种，zh/en/ja/...；不确定时可传空字符串让模型自动判断。
        timeout: 单次 HTTP 请求超时（秒）。
        chunk_seconds: 切片长度，默认 120 秒；太小会增加请求次数，太大会超限。
        max_base64_bytes: Base64 后的体积上限，默认 10MB。
        ffmpeg: 可选 FFmpeg 路径。
    """

    def __init__(
        self,
        api_key: str,
        base_url: str,
        *,
        model: str = "qwen3-asr-flash",
        language: str = "zh",
        timeout: int = 180,
        chunk_seconds: float = 120.0,
        max_base64_bytes: int = 10 * 1024 * 1024,
        ffmpeg: Optional[PathLike] = None,
    ) -> None:
        if not api_key:
            raise ValueError("缺少 DashScope API Key")
        if not base_url:
            raise ValueError("缺少 DashScope base_url")
        self.api_key = api_key
        # 去掉末尾斜杠，避免拼出 //chat/completions
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.language = language
        self.timeout = timeout
        # 至少 10 秒，避免调用方误传 0 导致无限切片
        self.chunk_seconds = max(10.0, float(chunk_seconds))
        self.max_base64_bytes = max_base64_bytes
        self.ffmpeg = find_ffmpeg(ffmpeg)
        self.endpoint = self.base_url + "/chat/completions"

    def transcribe(
        self,
        audio_path: PathLike,
        *,
        language: Optional[str] = None,
        chunk_seconds: Optional[float] = None,
        progress: Optional[ProgressCallback] = None,
    ) -> ASRResult:
        """转写一个本地音频文件。

        参数：
            audio_path: 待转写音频路径。
            language: 覆盖实例默认语种。
            chunk_seconds: 覆盖实例默认切片长度。
            progress: 可选回调，每完成一段调用一次 progress(done, total)。

        返回：
            ASRResult，text 为全文，segments 含每段时间范围。
        """
        path = Path(audio_path).expanduser().resolve()
        if not path.is_file():
            raise ASRError(f"音频文件不存在：{path}")

        # 先探测时长和音轨；没有音轨的文件没必要上传
        info = probe_media(path, self.ffmpeg)
        if not info.has_audio:
            raise ASRError(f"文件没有音轨：{path}")

        duration = info.duration or 0.0
        chunk = float(chunk_seconds or self.chunk_seconds)
        # 向上取整：463 秒 / 120 秒 = 3.86，需要 4 段
        total = max(1, math.ceil(duration / chunk)) if duration > 0 else 1
        language = language or self.language

        segments = []
        # 汇总各片的 usage，方便最后展示总 token/音频秒数
        usage_total = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "seconds": 0,
        }

        # 统一转成 16k/单声道/64k MP3 再切片：体积小，且各段格式一致。
        # 临时目录退出 with 块时自动删除，不会污染项目 output 目录。
        import tempfile

        with tempfile.TemporaryDirectory(prefix="qwen_asr_") as tmp_dir:
            tmp = Path(tmp_dir)
            for index in range(total):
                start = index * chunk
                part_duration = None
                if duration > 0:
                    # 最后一段可能不足 chunk 秒；max(0.05, ...) 防止浮点误差产生 0 秒
                    part_duration = min(chunk, max(0.05, duration - start))
                chunk_path = tmp / f"chunk_{index:03d}.mp3"

                # 复用视频/音频分离类，把源音频的 [start, start+part_duration)
                # 转成一个独立的 MP3 切片。
                converter = VideoAudioExtractor(path, ffmpeg=self.ffmpeg)
                converter.extract(
                    chunk_path,
                    format="mp3",
                    sample_rate=16000,
                    channels=1,
                    bitrate="64k",
                    start=start if index else None,
                    duration=part_duration if duration > 0 else None,
                    overwrite=True,
                )

                text, usage = self._request(chunk_path, language)
                segments.append(
                    ASRSegment(
                        start=start,
                        end=(start + part_duration) if part_duration else duration,
                        text=text,
                    )
                )

                # usage 的字段在不同模型/版本可能缺失，逐项安全累加
                for key in usage_total:
                    try:
                        usage_total[key] += int(usage.get(key) or 0)
                    except (TypeError, ValueError):
                        pass

                if progress:
                    progress(index + 1, total)

        # 段之间用换行分隔：既保留切片边界，也方便人工校对
        full_text = "\n".join(seg.text.strip() for seg in segments if seg.text.strip())
        return ASRResult(
            text=full_text,
            provider="aliyun",
            model=self.model,
            duration=duration,
            segments=segments,
            usage=usage_total,
        )

    def _request(self, audio_path: Path, language: str) -> tuple:
        """把单个音频切片发给阿里云，返回 (文本, usage)。

        请求体遵循 OpenAI 兼容格式：
            messages[0].content[0] = {
                "type": "input_audio",
                "input_audio": {"data": "data:audio/mpeg;base64,..."}
            }
        另外通过非标准的 asr_options 控制语种和数字格式化（ITN）。
        """
        try:
            payload_bytes = audio_path.read_bytes()
        except OSError as exc:
            raise ASRError(f"读取音频切片失败：{exc}") from exc

        if not payload_bytes:
            raise ASRError(f"音频切片为空：{audio_path}")

        # Base64 会让体积增大约 1/3，所以要在编码后检查 10MB 上限
        b64 = base64.b64encode(payload_bytes).decode("ascii")
        if len(b64) > self.max_base64_bytes:
            raise ASRError(
                f"音频切片 Base64 后为 {len(b64) / 1024 / 1024:.1f}MB，"
                f"超过接口上限 {self.max_base64_bytes / 1024 / 1024:.0f}MB；"
                "请减小 chunk_seconds 或码率"
            )

        # 根据后缀选择 MIME；默认 audio/mpeg
        mime = _MIME_TYPES.get(audio_path.suffix.lower().lstrip("."), "audio/mpeg")
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": f"data:{mime};base64,{b64}",
                            },
                        }
                    ],
                }
            ],
            "stream": False,
            # enable_itn=True 会把“一百二十三”转成“123”，适合字幕/笔记
            "asr_options": {"language": language, "enable_itn": True},
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        # 最多 3 次尝试：网络异常/限流/5xx 做指数退避，4xx 直接报错
        last_error = None
        for attempt in range(3):
            try:
                response = requests.post(
                    self.endpoint,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                last_error = ASRError(f"请求阿里云 ASR 失败：{exc}")
                if attempt < 2:
                    time.sleep(2 ** attempt)  # 1s、2s
                    continue
                raise last_error

            if response.status_code == 200:
                data = _response_json(response, "阿里云 ASR")
                choices = data.get("choices") or []
                if not choices:
                    raise ASRError(
                        "阿里云 ASR 未返回识别结果：" + json.dumps(data, ensure_ascii=False)[:500]
                    )

                # 正常情况下 content 是字符串；部分兼容实现可能返回
                # [{"text": "..."}] 结构，这里一并兼容。
                content = (choices[0].get("message") or {}).get("content")
                if isinstance(content, list):
                    text = "".join(
                        str(part.get("text", "")) if isinstance(part, dict) else str(part)
                        for part in content
                    )
                else:
                    text = str(content or "")
                usage = data.get("usage") or {}
                return text.strip(), usage

            data = _response_json(response, "阿里云 ASR")
            message = _extract_error_message(data, response.text[:300])

            # 限流 / 服务端错误：退避后重试
            if response.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                last_error = ASRError(f"阿里云 ASR 暂时失败（HTTP {response.status_code}）：{message}")
                time.sleep(2 ** attempt)
                continue

            if response.status_code == 401:
                raise ASRError("阿里云 ASR 鉴权失败：请检查 DASHSCOPE_API_KEY 是否有效")
            raise ASRError(f"阿里云 ASR 失败（HTTP {response.status_code}）：{message}")

        raise last_error or ASRError("阿里云 ASR 失败")


class IFlytekASR:
    """讯飞录音文件转写（LFASR v2）。

    流程：
        1. upload：把本地音频流 POST 到 /upload，拿 orderId；
        2. getResult：轮询 /getResult，status=4 表示完成，-1 表示失败；
        3. parse：orderResult 是一个“JSON 字符串套 JSON 字符串”的结构，
           需要逐层解析出 lattice -> json_1best -> st.rt -> ws -> cw。

    音频限制：
        - 大小 <= 500MB；
        - 时长 <= 5 小时；
        - 账户必须有剩余转写时长，否则返回 26625。

    参数：
        app_id: 讯飞开放平台 APPID。
        secret_key: 讯飞 SecretKey，仅用于本地计算签名，不会发送给服务端。
        base_url: API 根地址，默认官方地址。
        poll_interval: 轮询间隔（秒）。
        timeout: 整体等待上限（秒）。
        ffmpeg: 可选 FFmpeg 路径。
    """

    # 常见错误码 -> 可操作的中文提示。
    # 完整错误码见 https://www.xfyun.cn/doc/asr/ifasr_new/API.html
    _ERRORS = {
        "26600": "转写业务通用错误，请检查请求参数",
        "26601": "非法应用信息，请检查 APPID 是否正确",
        "26602": "任务 ID 不存在",
        "26603": "接口访问频率受限",
        "26604": "获取结果次数超过限制",
        "26605": "任务正在处理中",
        "26606": "空音频",
        "26607": "转写语种未授权或已过期",
        "26621": "预处理文件大小超过 500MB",
        "26622": "预处理音频时长超过 5 小时",
        "26623": "预处理音频格式不支持",
        "26625": "预处理服务时长不足：讯飞账户没有剩余转写时长，请到讯飞控制台为“录音文件转写”充值或领取免费包",
        "26631": "音频文件大小超过 500MB",
        "26632": "音频时长超过 5 小时",
        "26633": "音频服务时长不足，请充值",
        "26643": "计算音频时长失败，请检查音频是否损坏",
        "26650": "音频格式转换失败，请检查音频是否损坏",
    }

    # orderInfo.failType -> 失败原因
    _FAIL_TYPES = {
        1: "音频上传失败",
        2: "音频转码失败",
        3: "音频识别失败",
        4: "音频时长超限（最大 5 小时）",
        5: "音频校验失败（duration 与真实时长不符）",
        6: "静音文件",
        7: "翻译失败",
        8: "账号无翻译权限",
        9: "转写质检失败",
        10: "转写质检未匹配出关键词",
        # 11 常见于 resultType 里带了 predict（质检），但账号没开通质检。
        # 这种情况 orderResult 里有时仍然有完整的 lattice，可以照常解析。
        11: "创建任务时未开启质检或翻译能力",
        99: "其他错误",
    }

    def __init__(
        self,
        app_id: str,
        secret_key: str,
        *,
        base_url: str = "https://raasr.xfyun.cn/v2/api",
        poll_interval: float = 5.0,
        timeout: float = 1800.0,
        ffmpeg: Optional[PathLike] = None,
    ) -> None:
        if not app_id or not secret_key:
            raise ValueError("缺少讯飞 APPID 或 SecretKey")
        self.app_id = app_id
        self.secret_key = secret_key
        self.base_url = base_url.rstrip("/")
        # 轮询间隔至少 1 秒，避免请求过密触发限流
        self.poll_interval = max(1.0, float(poll_interval))
        self.timeout = timeout
        self.ffmpeg = find_ffmpeg(ffmpeg)

    def _signature(self, ts: str) -> str:
        """按讯飞规则生成 signa 签名。

        公式：
            signa = Base64(HmacSHA1(MD5(appid + ts), secret_key))

        注意：
            - MD5 得到的是 32 位十六进制字符串，再把它作为 HMAC 的“消息”；
            - HMAC 的 key 是 secret_key；
            - 最后对二进制摘要做 Base64。
        """
        digest = hashlib.md5((self.app_id + ts).encode("utf-8")).hexdigest()
        signa = hmac.new(
            self.secret_key.encode("utf-8"),
            digest.encode("utf-8"),
            hashlib.sha1,
        ).digest()
        return base64.b64encode(signa).decode("ascii")

    def _raise_for_code(self, data: dict, action: str) -> None:
        """检查讯飞响应中的 code；000000 表示成功，其余抛 ASRError。"""
        code = str(data.get("code", ""))
        if code == "000000":
            return
        # 优先用本地维护的中文提示；没有收录的错误码退回服务端 descInfo
        message = self._ERRORS.get(code) or data.get("descInfo") or "未知错误"
        raise ASRError(f"讯飞{action}失败（错误码 {code}）：{message}")

    def transcribe(
        self,
        audio_path: PathLike,
        *,
        language: str = "cn",
        hotword: Optional[Union[str, Iterable[str]]] = None,
        role_type: int = 0,
        result_type: str = "transfer",
        progress: Optional[Callable[[str], None]] = None,
    ) -> ASRResult:
        """转写一个本地音频文件。

        参数：
            audio_path: 音频路径（支持 mp3/wav/m4a 等讯飞支持的格式）。
            language: cn/en/ja/ko/...，默认中文。
            hotword: 热词，字符串或字符串列表，用于提升人名/术语识别率。
            role_type: 0=不分离说话人，1=通用角色分离。
            result_type: getResult 的 resultType。默认只要 transfer（转写）；
                如果账号开通了质检，可传 "transfer,predict"。
                注意：没开通质检却传 predict，会得到 failType=11。
            progress: 可选进度回调，参数是一句中文状态。

        返回：
            ASRResult。
        """
        path = Path(audio_path).expanduser().resolve()
        if not path.is_file():
            raise ASRError(f"音频文件不存在：{path}")

        # 讯飞接口的硬限制：500MB、不能为空
        if path.stat().st_size > 500 * 1024 * 1024:
            raise ASRError("音频文件超过讯飞 500MB 上限")
        if path.stat().st_size == 0:
            raise ASRError("音频文件为空")

        info = probe_media(path, self.ffmpeg)
        if not info.has_audio:
            raise ASRError(f"文件没有音轨：{path}")
        duration = info.duration or 0.0

        # 第一步：上传，拿到订单号
        order_id = self._upload(
            path,
            duration=duration,
            language=language,
            hotword=hotword,
            role_type=role_type,
        )
        if progress:
            progress(f"已上传，orderId={order_id}，等待转写…")

        # 第二步：轮询直到完成，第三步：解析嵌套 JSON
        content = self._wait_result(
            order_id,
            result_type=result_type,
            progress=progress,
        )
        return self._parse_result(content, duration=duration)

    def _upload(
        self,
        path: Path,
        *,
        duration: float,
        language: str,
        hotword: Optional[Union[str, Iterable[str]]],
        role_type: int,
    ) -> str:
        """上传音频并返回 orderId。"""
        ts = str(int(time.time()))
        params = {
            "appId": self.app_id,
            "signa": self._signature(ts),
            "ts": ts,
            "fileSize": path.stat().st_size,
            "fileName": path.name,
            # 官方文档说 duration 当前不严格校验，但传真实值更稳妥；
            # 拿不到时长时退化为 200 秒（官方 demo 的写法）。
            "duration": max(1, int(round(duration))) if duration else 200,
            "language": language,
            "roleType": int(role_type),
        }
        # 热词用竖线分隔，例如 "张三|阿里巴巴|大模型"
        if hotword:
            if isinstance(hotword, str):
                params["hotWord"] = hotword
            else:
                params["hotWord"] = "|".join(str(item) for item in hotword)

        try:
            # 以二进制流上传，避免一次性把大文件读进内存
            with path.open("rb") as audio_file:
                response = requests.post(
                    self.base_url + "/upload",
                    params=params,
                    data=audio_file,
                    headers={"Content-Type": "application/octet-stream"},
                    timeout=300,
                )
        except requests.RequestException as exc:
            raise ASRError(f"上传音频到讯飞失败：{exc}") from exc

        data = _response_json(response, "讯飞")
        self._raise_for_code(data, "上传")
        order_id = (data.get("content") or {}).get("orderId")
        if not order_id:
            raise ASRError(f"讯飞上传成功但没有返回 orderId：{data}")
        return str(order_id)

    @staticmethod
    def _has_transcription(content: dict) -> bool:
        """判断返回内容里是否已经有可解析的 lattice。

        为什么需要这个判断：
        讯飞有时会返回 status=-1、failType=11，但同时已经给出了完整的
        orderResult（lattice）。这通常是因为请求了 predict（质检）但账号
        没开通质检，转写本身其实已经完成。此时应该继续解析，而不是直接
        把已经拿到的结果丢掉。

        返回：
            True 表示 orderResult 中至少有一个 lattice/lattice2 句子。
        """
        raw = content.get("orderResult")
        if not raw:
            return False
        if isinstance(raw, str):
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                return False
        elif isinstance(raw, dict):
            data = raw
        else:
            return False
        lattice = data.get("lattice") or data.get("lattice2") or []
        return isinstance(lattice, list) and len(lattice) > 0

    def _wait_result(
        self,
        order_id: str,
        *,
        result_type: str = "transfer",
        progress: Optional[Callable[[str], None]] = None,
    ) -> dict:
        """轮询 getResult，直到订单完成/失败/超时。

        讯飞订单状态：
            0  订单已创建
            3  处理中
            4  已完成（成功）
            -1 失败

        重要兼容逻辑：
            如果 status=-1 但 orderResult 里已经有 lattice（常见于
            failType=11：请求了 predict 但没开通质检），仍然返回结果。
            这样和老师截图里的返回保持一致，不会把已经转写好的文本丢掉。

        返回：
            content 字典（包含 orderInfo 和 orderResult）。
        """
        ts = str(int(time.time()))
        params = {
            "appId": self.app_id,
            "signa": self._signature(ts),
            "ts": ts,
            "orderId": order_id,
            # 默认只取转写结果。不要默认带 predict：
            # 账号没开通质检时会产生 failType=11。
            "resultType": result_type,
        }
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                response = requests.post(
                    self.base_url + "/getResult",
                    params=params,
                    timeout=60,
                )
            except requests.RequestException as exc:
                raise ASRError(f"查询讯飞转写结果失败：{exc}") from exc

            data = _response_json(response, "讯飞")

            # 26605 表示任务还在处理中，不是真正的失败，继续等待
            if str(data.get("code")) == "26605":
                status = 3
                content = data.get("content") or {}
            else:
                self._raise_for_code(data, "查询")
                content = data.get("content") or {}
                order_info = content.get("orderInfo") or {}
                status = int(order_info.get("status", 0))
                fail_type = int(order_info.get("failType", 0) or 0)
                has_result = self._has_transcription(content)

                # 正常完成
                if status == 4:
                    if fail_type and not has_result:
                        reason = self._FAIL_TYPES.get(fail_type, f"failType={fail_type}")
                        raise ASRError(f"讯飞转写失败：{reason}")
                    return content

                # 异常状态，但已经有转写结果：优先保留结果
                if status == -1 and has_result:
                    if progress:
                        progress(
                            f"讯飞 status=-1（failType={fail_type}），"
                            "但已返回转写结果，继续解析…"
                        )
                    return content

                # 真正失败：订单失败且没有可解析结果
                if fail_type:
                    reason = self._FAIL_TYPES.get(fail_type, f"failType={fail_type}")
                    raise ASRError(f"讯飞转写失败：{reason}")
                if status == -1:
                    raise ASRError("讯飞转写失败：订单状态为 -1（未返回具体 failType）")

            if progress:
                progress("转写中…" if status in (0, 3) else f"status={status}")
            if time.monotonic() >= deadline:
                raise ASRError(f"讯飞转写超时（{self.timeout:.0f}s），orderId={order_id}")
            time.sleep(self.poll_interval)

    @staticmethod
    def _parse_result(content: dict, *, duration: float) -> ASRResult:
        """解析 getResult 返回的嵌套 JSON。

        orderResult 的结构大致是：
            {
              "lattice": [
                {"json_1best": "{\"st\":{\"rt\":[{\"ws\":[{\"cw\":[{\"w\":\"这\"}]}]}]}}"}
              ]
            }
        也就是“JSON 字符串里又套了一层 JSON 字符串”，所以需要逐层 loads。
        """
        order_info = content.get("orderInfo") or {}
        order_result = content.get("orderResult") or ""

        # 第一层：orderResult 本身是字符串
        if isinstance(order_result, str):
            try:
                order_result = json.loads(order_result) if order_result.strip() else {}
            except json.JSONDecodeError as exc:
                raise ASRError(f"解析讯飞转写结果失败：{exc}") from exc
        if not isinstance(order_result, dict):
            order_result = {}

        # lattice 是“顺滑后”的结果；没有时退回 lattice2（原始结果）
        lattice = order_result.get("lattice") or order_result.get("lattice2") or []
        segments = []
        for item in lattice:
            if not isinstance(item, dict):
                continue

            # 第二层：json_1best 通常也是字符串，少数情况下直接是 dict
            best = item.get("json_1best")
            if isinstance(best, str):
                try:
                    best = json.loads(best)
                except json.JSONDecodeError:
                    # 单句解析失败不影响其他句子，跳过即可
                    continue
            if not isinstance(best, dict):
                continue

            st = best.get("st") or {}
            words = []
            # 第三层：st.rt[].ws[].cw[0].w 才是词
            for rt in st.get("rt") or []:
                if not isinstance(rt, dict):
                    continue
                for ws in rt.get("ws") or []:
                    if not isinstance(ws, dict):
                        continue
                    candidates = ws.get("cw") or []
                    if not candidates:
                        continue
                    # cw 是候选词列表，第一个通常是置信度最高的
                    word = candidates[0].get("w", "")
                    if word:
                        words.append(str(word))
            text = "".join(words).strip()
            if not text:
                continue

            # bg/ed 单位是毫秒，转换成秒
            try:
                start = float(st.get("bg", 0)) / 1000.0
                end = float(st.get("ed", 0)) / 1000.0
            except (TypeError, ValueError):
                start = end = 0.0
            segments.append(ASRSegment(start=start, end=end, text=text))

        full_text = "\n".join(seg.text for seg in segments)

        # 讯飞返回的 realDuration 是毫秒；取不到时用传入的秒数兜底
        real_duration_ms = order_info.get("realDuration")
        real_duration = (
            float(real_duration_ms) / 1000.0
            if real_duration_ms not in (None, "", 0, "0")
            else duration
        )
        return ASRResult(
            text=full_text,
            provider="iflytek",
            model="lfasr",
            duration=real_duration,
            segments=segments,
            usage={
                "original_duration_ms": order_info.get("originalDuration"),
                "real_duration_ms": order_info.get("realDuration"),
            },
        )


def transcribe_file(
    audio: Union[PathLike, AudioFile],
    *,
    provider: str = "aliyun",
    settings=None,
    **kwargs,
) -> ASRResult:
    """按 provider 选择转写服务，适合脚本里“一行调用”。

    参数：
        audio: 音频路径，或 VideoAudioExtractor.extract() 返回的 AudioFile。
        provider: aliyun/iflytek（也接受 qwen、dashscope、xfyun、lfasr 别名）。
        settings: 可选的 Settings 实例；不传则自动加载 .env。
        **kwargs: 透传给具体客户端，例如 chunk_seconds、language、timeout。

    返回：
        ASRResult。
    """
    # 延迟导入，避免 config.py 与 asr.py 形成循环依赖
    from config import Settings

    settings = settings or Settings.load()
    path = audio.path if isinstance(audio, AudioFile) else Path(audio)
    provider = provider.lower().strip()

    if provider in ("aliyun", "qwen", "dashscope"):
        settings.require_dashscope()
        client = QwenASR(
            api_key=settings.dashscope_api_key,
            base_url=settings.dashscope_base_url,
            model=settings.qwen_asr_model,
            **kwargs,
        )
        return client.transcribe(path)

    if provider in ("iflytek", "xfyun", "lfasr"):
        settings.require_iflytek()
        client = IFlytekASR(
            app_id=settings.iflytek_app_id,
            secret_key=settings.iflytek_secret_key,
            base_url=settings.iflytek_base_url,
            **kwargs,
        )
        return client.transcribe(path)

    raise ValueError(f"未知的转写服务：{provider}（可选 aliyun / iflytek）")
