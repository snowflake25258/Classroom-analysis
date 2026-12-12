# -*- coding: utf-8 -*-
"""从视频中分离音频并保存为音频文件。

核心类：VideoAudioExtractor
    video = VideoAudioExtractor("test.mp4")
    audio = video.extract("output/test_audio.mp3")
    print(audio.path, audio.duration)

设计要点：
1. 只依赖 FFmpeg，不依赖 moviepy 等体积较大的库；
2. 优先使用系统 PATH 中的 ffmpeg，找不到时使用 imageio-ffmpeg 自带的
   二进制文件，因此 Windows 上不装系统级 FFmpeg 也能直接运行；
3. 输出时先写临时文件，成功后再原子替换，避免程序中断留下半截文件；
4. 默认转成 16kHz、单声道、64kbps 的 MP3，这是语音识别最常用的参数，
   文件也比较小。
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Union

# 允许调用方传字符串路径或 pathlib.Path
PathLike = Union[str, os.PathLike]

# Windows 下 subprocess 默认会弹出黑色控制台窗口。
# CREATE_NO_WINDOW 让 ffmpeg 在后台静默执行；非 Windows 平台传 0 即可。
_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

# 输出格式 -> (FFmpeg 音频编码器, 容器/后缀名)
# 第二个元素目前主要用于可读性，实际输出格式由临时文件后缀决定。
_AUDIO_CODECS = {
    "mp3": ("libmp3lame", "mp3"),   # 兼容性最好，语音场景体积小
    "wav": ("pcm_s16le", "wav"),   # 无损 PCM，体积大，适合后续处理
    "flac": ("flac", "flac"),      # 无损压缩
    "m4a": ("aac", "m4a"),         # AAC 音频，MP4 容器
    "aac": ("aac", "aac"),         # 裸 AAC/ADTS 流
    "ogg": ("libvorbis", "ogg"),   # Ogg Vorbis
    "opus": ("libopus", "opus"),   # Opus，低码率语音表现好
}

# 音频后缀 -> MIME 类型。
# 阿里云 Qwen-ASR 要求把本地音频编码成 Data URI，格式为
#   data:audio/mpeg;base64,xxxx
# 这里集中维护映射，asr.py 会复用。
_MIME_TYPES = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "flac": "audio/flac",
    "m4a": "audio/mp4",
    "aac": "audio/aac",
    "ogg": "audio/ogg",
    "opus": "audio/opus",
}


class VideoAudioError(Exception):
    """本模块所有异常的基类。

    调用方可以只捕获 VideoAudioError 来处理“文件不存在、没有音轨、
    FFmpeg 执行失败”等所有音频分离相关问题。
    """


class FFmpegNotFoundError(VideoAudioError):
    """找不到可执行的 FFmpeg 时抛出。"""


class InvalidMediaError(VideoAudioError):
    """输入文件不存在，或不是 FFmpeg 能识别的媒体文件时抛出。"""


class NoAudioStreamError(VideoAudioError):
    """视频容器里没有音轨时抛出（例如纯画面 MP4）。"""


class AudioExtractionError(VideoAudioError):
    """FFmpeg 执行失败、输出为空或输出文件损坏时抛出。"""


@dataclass(frozen=True)
class MediaInfo:
    """媒体文件的基本信息（由 FFmpeg 的探测输出解析而来）。

    该对象是只读的（frozen=True），创建后不会被意外修改。
    """

    path: Path                       # 媒体文件的绝对路径
    duration: Optional[float]        # 总时长（秒）；无法解析时为 None
    has_audio: bool                  # 是否至少包含一条音轨
    audio_codec: Optional[str] = None  # 第一条音轨的编码，如 aac、mp3
    sample_rate: Optional[int] = None  # 采样率，如 44100
    channels: Optional[int] = None     # 声道数：1=单声道，2=立体声
    format_name: Optional[str] = None  # 容器格式，如 mov、mp3

    def to_dict(self) -> dict:
        """转成可直接 JSON 序列化的字典（Path 转字符串）。"""
        data = asdict(self)
        data["path"] = str(self.path)
        return data


@dataclass(frozen=True)
class AudioFile:
    """分离出来的音频文件及其元数据。

    extract() 成功时返回该对象；调用方不需要再自己调 ffprobe。
    """

    path: Path                    # 输出音频的绝对路径
    source: Path                  # 来源视频的绝对路径
    format: str                   # 输出格式：mp3/wav/...
    duration: float               # 输出音频时长（秒）
    sample_rate: Optional[int]    # 实际采样率
    channels: Optional[int]       # 实际声道数
    codec: Optional[str]          # 实际编码器，如 libmp3lame 输出为 mp3
    size_bytes: int               # 文件大小（字节）

    @property
    def size_mb(self) -> float:
        """文件大小，单位 MB，保留两位小数，便于日志展示。"""
        return round(self.size_bytes / 1024 / 1024, 2)

    def to_dict(self) -> dict:
        """转成可直接 JSON 序列化的字典。"""
        data = asdict(self)
        data["path"] = str(self.path)
        data["source"] = str(self.source)
        data["size_mb"] = self.size_mb
        return data

    def __str__(self) -> str:
        """命令行/日志里的一行摘要。"""
        return (
            f"{self.path}  ({self.format}, {self.duration:.1f}s, "
            f"{self.sample_rate or '?'}Hz, {self.channels or '?'}ch, {self.size_mb}MB)"
        )


def _decode(data: bytes) -> str:
    """解码 FFmpeg 写到 stderr 的文本。

    FFmpeg 在 Windows 中文系统上可能按 GBK 输出文件名/提示，而英文环境
    一般是 UTF-8，所以依次尝试 UTF-8、GBK、mbcs，最后用替换字符兜底，
    保证不会因为解码失败而中断主流程。
    """
    for encoding in ("utf-8", "gbk", "mbcs"):
        try:
            return data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


def find_ffmpeg(explicit: Optional[PathLike] = None) -> str:
    """按优先级查找可用的 ffmpeg 可执行文件。

    查找顺序：
    1. 调用方显式传入的 explicit（文件路径或命令名）；
    2. 环境变量 FFMPEG_BINARY；
    3. 系统 PATH 中的 ffmpeg；
    4. imageio-ffmpeg 包自带的 ffmpeg（Windows 无系统 FFmpeg 时的兜底）。

    每个候选都会执行一次 `ffmpeg -version` 验证，避免找到损坏的 exe。

    参数：
        explicit: 可选的 ffmpeg 路径或命令名。

    返回：
        可执行文件的绝对/相对路径字符串。

    异常：
        FFmpegNotFoundError: 所有候选都不可用时抛出。
    """
    candidates = []

    # 1) 调用方显式指定：可以是完整路径，也可以是 PATH 中的命令名
    if explicit:
        explicit_path = Path(explicit).expanduser()
        if explicit_path.is_file():
            candidates.append(explicit_path)
        else:
            found = shutil.which(str(explicit))
            if found:
                candidates.append(Path(found))

    # 2) 环境变量，适合在 CI 或虚拟环境中固定 FFmpeg 版本
    env_path = os.environ.get("FFMPEG_BINARY")
    if env_path:
        candidates.append(Path(env_path).expanduser())

    # 3) 系统 PATH
    on_path = shutil.which("ffmpeg")
    if on_path:
        candidates.append(Path(on_path))

    # 4) imageio-ffmpeg 自带二进制，pip install imageio-ffmpeg 后即可用
    try:
        import imageio_ffmpeg  # type: ignore

        candidates.append(Path(imageio_ffmpeg.get_ffmpeg_exe()))
    except Exception:
        # 没安装 imageio-ffmpeg 不影响其他候选，继续检查前面的路径
        pass

    for candidate in candidates:
        try:
            if not candidate.is_file():
                continue
            # 真正执行一次，确认不是空文件/损坏的二进制
            result = subprocess.run(
                [str(candidate), "-version"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=15,
                creationflags=_CREATE_NO_WINDOW,
            )
            if result.returncode == 0:
                return str(candidate)
        except (OSError, subprocess.SubprocessError):
            # 当前候选不可用，继续尝试下一个
            continue

    raise FFmpegNotFoundError(
        "找不到可用的 FFmpeg。请执行 `pip install imageio-ffmpeg`，"
        "或安装 FFmpeg 并把它加入 PATH，也可以用 ffmpeg= 参数指定路径。"
    )


def _parse_channels(text: str) -> Optional[int]:
    """把 FFmpeg 的声道描述转换成整数。

    FFmpeg 可能输出 mono、stereo、1 channels、2 channels 等写法，
    这里优先匹配英文别名，匹配不到再取第一个数字。
    """
    text = text.strip().lower()
    if "mono" in text:
        return 1
    if "stereo" in text:
        return 2
    match = re.search(r"(\d+)", text)
    return int(match.group(1)) if match else None


def probe_media(path: PathLike, ffmpeg: Optional[str] = None) -> MediaInfo:
    """用 `ffmpeg -i` 读取媒体文件的时长、音轨和编码信息。

    注意：`ffmpeg -i file` 在没有指定输出文件时一定会返回非 0 退出码，
    但媒体信息会完整写到 stderr，因此这里不检查 returncode，只解析文本。

    参数：
        path: 媒体文件路径。
        ffmpeg: 可选的 ffmpeg 可执行文件路径；不传则自动查找。

    返回：
        MediaInfo 对象。

    异常：
        InvalidMediaError: 文件不存在，或完全无法识别。
    """
    media_path = Path(path).expanduser()
    if not media_path.is_file():
        raise InvalidMediaError(f"文件不存在：{media_path}")

    ffmpeg_exe = ffmpeg or find_ffmpeg()
    result = subprocess.run(
        [ffmpeg_exe, "-hide_banner", "-i", str(media_path)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
        creationflags=_CREATE_NO_WINDOW,
    )
    output = _decode(result.stderr)

    # 解析形如 "Duration: 00:07:43.89, start: 0.000000, bitrate: ..."
    duration: Optional[float] = None
    duration_match = re.search(
        r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", output
    )
    if duration_match:
        hours, minutes, seconds = duration_match.groups()
        duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)

    # 找出所有音轨行，例如：
    # Stream #0:1[0x2](und): Audio: aac (LC) (...), 44100 Hz, mono, fltp, 43 kb/s
    audio_lines = [line for line in output.splitlines() if "Audio:" in line]
    has_audio = bool(audio_lines)
    codec = sample_rate = channels = None
    if audio_lines:
        # 只取第一条音轨的信息；多音轨场景下默认也只会分离第一条
        line = audio_lines[0]
        audio_match = re.search(
            r"Audio:\s*([^\s,]+)[^,]*,\s*(\d+)\s*Hz,\s*([^,]+),\s*([^,]+)",
            line,
        )
        if audio_match:
            codec = audio_match.group(1)
            sample_rate = int(audio_match.group(2))
            channels = _parse_channels(audio_match.group(3))

    # 解析容器格式，例如 "Input #0, mov,mp4,m4a,3gp,3g2,mj2, from ..."
    format_match = re.search(r"Input #0,\s*([^,]+)", output)
    format_name = format_match.group(1).strip() if format_match else None

    # 有些损坏文件既没有时长也没有音轨，FFmpeg 会提示 Invalid data found
    if duration is None and not has_audio and "Invalid data found" in output:
        raise InvalidMediaError(f"无法识别的媒体文件：{media_path}")

    return MediaInfo(
        path=media_path.resolve(),
        duration=duration,
        has_audio=has_audio,
        audio_codec=codec,
        sample_rate=sample_rate,
        channels=channels,
        format_name=format_name,
    )


class VideoAudioExtractor:
    """接收一个视频文件，分离其音轨并保存为音频文件。

    典型用法：
        video = VideoAudioExtractor("test.mp4")
        audio = video.extract("output/test_audio.mp3")
        print(audio.path, audio.duration, audio.size_mb)

    该类只负责“取音轨、转格式、落盘”，不做语音识别。语音识别在 asr.py 中，
    这样音频处理和网络请求可以分别测试、分别复用。

    属性：
        video_path: 输入视频的绝对路径。
        ffmpeg: 实际使用的 ffmpeg 可执行文件路径。
        overwrite: 默认是否覆盖已存在的输出文件。

    参数：
        video_path: 视频（或任何带音轨的媒体）路径。
        ffmpeg: 可选，ffmpeg 路径；默认自动查找。
        overwrite: 输出文件已存在时是否覆盖，默认 False。
    """

    def __init__(
        self,
        video_path: PathLike,
        *,
        ffmpeg: Optional[PathLike] = None,
        overwrite: bool = False,
    ) -> None:
        # 统一转成绝对路径，避免后续 subprocess 的工作目录影响相对路径
        self.video_path = Path(video_path).expanduser().resolve()
        self.overwrite = overwrite
        if not self.video_path.is_file():
            raise InvalidMediaError(f"视频文件不存在：{self.video_path}")
        # 在构造阶段就确定 ffmpeg，后续 extract 不再重复查找
        self.ffmpeg = find_ffmpeg(ffmpeg)
        # 探测结果缓存：同一实例多次调用 extract 时只探测一次输入
        self._info: Optional[MediaInfo] = None

    @property
    def info(self) -> MediaInfo:
        """输入媒体的详细信息，首次访问时探测并缓存。"""
        if self._info is None:
            self._info = probe_media(self.video_path, self.ffmpeg)
        return self._info

    @staticmethod
    def available_formats() -> tuple:
        """返回支持的输出格式元组，供 CLI/界面做选项校验。"""
        return tuple(_AUDIO_CODECS)

    def _resolve_output(
        self, output: Optional[PathLike], fmt: Optional[str]
    ) -> tuple[Path, str]:
        """把“输出参数”解析成最终的绝对路径和格式。

        支持三种写法：
        1. output 为 None：输出到视频同目录，文件名相同、后缀为 fmt；
        2. output 是目录（或带结尾斜杠）：输出到该目录，文件名取视频名；
        3. output 是文件：以后缀名为准；如果同时传了 fmt，二者必须一致。

        返回：
            (最终绝对路径, 规范化后的格式)
        """
        # 统一格式写法：允许传入 ".MP3" 这类带点、带大小写的值
        fmt = (fmt or "").lower().lstrip(".")
        if fmt and fmt not in _AUDIO_CODECS:
            raise ValueError(
                f"不支持的音频格式：{fmt}；可选：{', '.join(_AUDIO_CODECS)}"
            )

        if output is None:
            # 没指定输出：与视频同目录、同主文件名，只换后缀
            fmt = fmt or "mp3"
            final_path = self.video_path.with_suffix("." + fmt)
        else:
            raw = str(output)
            output_path = Path(output).expanduser()

            # 情况 A：传的是目录。is_dir() 处理已存在目录；
            # raw.endswith 处理“目录还不存在但以斜杠结尾”的写法。
            if output_path.is_dir() or raw.endswith(("/", "\\")):
                fmt = fmt or "mp3"
                final_path = output_path / f"{self.video_path.stem}.{fmt}"
            else:
                suffix = output_path.suffix.lower().lstrip(".")
                if suffix:
                    # 情况 B：传的是带后缀的文件，后缀必须受支持
                    if suffix not in _AUDIO_CODECS:
                        raise ValueError(
                            f"不支持的输出后缀：.{suffix}；"
                            f"可选：{', '.join(_AUDIO_CODECS)}"
                        )
                    # 例如 output=out.wav 且 format=mp3，属于明显冲突，直接报错
                    if fmt and fmt != suffix:
                        raise ValueError(
                            f"输出后缀 .{suffix} 与 format={fmt} 不一致"
                        )
                    fmt = suffix
                else:
                    # 情况 C：传的是没有后缀的文件名，按 fmt 补后缀
                    fmt = fmt or "mp3"
                    output_path = output_path.with_suffix("." + fmt)
                final_path = output_path

        # 转绝对路径，便于日志输出和后续比较
        final_path = final_path.resolve()
        # 防止把输出写成输入本身，导致源视频被覆盖
        if final_path == self.video_path:
            raise ValueError("输出路径不能和输入视频相同")

        return final_path, fmt

    def extract(
        self,
        output: Optional[PathLike] = None,
        *,
        format: Optional[str] = None,
        sample_rate: int = 16000,
        channels: int = 1,
        bitrate: str = "64k",
        start: Optional[float] = None,
        duration: Optional[float] = None,
        audio_filter: Optional[str] = None,
        overwrite: Optional[bool] = None,
    ) -> AudioFile:
        """分离音频并保存为文件。

        参数：
            output: 输出文件或目录；默认与视频同目录、同名的 .mp3。
            format: mp3/wav/flac/m4a/aac/ogg/opus；默认从 output 后缀推断。
            sample_rate: 采样率，默认 16000（语音识别常用）。
            channels: 声道数，默认 1（单声道）。
            bitrate: 有损格式码率，默认 64k；无损格式会忽略。
            start: 从第几秒开始截取。
            duration: 截取多长，默认到结尾。
            audio_filter: 额外的 FFmpeg -af 过滤器，如
                "loudnorm=I=-16:TP=-1.5" 做响度标准化。
            overwrite: 是否覆盖已存在的输出文件；None 表示用实例默认值。

        返回：
            AudioFile：包含输出路径、时长、采样率、声道、编码和大小。

        异常：
            ValueError: 参数非法，或输出格式/后缀冲突。
            FileExistsError: 输出已存在且未允许覆盖。
            NoAudioStreamError: 输入没有音轨。
            AudioExtractionError: FFmpeg 执行失败或输出为空。
        """
        # ---------- 1. 参数校验 ----------
        if sample_rate <= 0:
            raise ValueError("sample_rate 必须大于 0")
        if channels <= 0:
            raise ValueError("channels 必须大于 0")
        if start is not None and start < 0:
            raise ValueError("start 不能为负数")
        if duration is not None and duration <= 0:
            raise ValueError("duration 必须大于 0")

        # ---------- 2. 解析输出路径、检查覆盖 ----------
        final_path, fmt = self._resolve_output(output, format)
        final_path.parent.mkdir(parents=True, exist_ok=True)
        do_overwrite = self.overwrite if overwrite is None else overwrite

        if final_path.exists() and not do_overwrite:
            raise FileExistsError(
                f"输出文件已存在：{final_path}；如需覆盖请加 --force 或 overwrite=True"
            )

        # ---------- 3. 提前检查音轨 ----------
        # 纯画面视频直接给出明确错误，而不是让 ffmpeg 报 "Stream map ... matches no streams"
        if not self.info.has_audio:
            raise NoAudioStreamError(f"该文件没有音轨：{self.video_path}")

        # ---------- 4. 构造临时输出路径 ----------
        # 临时文件放在目标目录内，保证 os.replace 是同一磁盘卷上的原子操作。
        # 文件名加入随机后缀，避免并发调用时互相覆盖。
        temp_path = final_path.with_name(
            f".{final_path.stem}.{uuid.uuid4().hex[:8]}.part{final_path.suffix}"
        )

        # ---------- 5. 组装 FFmpeg 命令 ----------
        codec, _ = _AUDIO_CODECS[fmt]
        cmd = [
            self.ffmpeg,
            "-hide_banner",   # 不打印版本/编译信息
            "-loglevel", "error",  # 只输出错误，避免日志刷屏
            "-nostdin",       # 禁止 ffmpeg 读取标准输入，防止卡住
            "-y",             # 临时文件路径唯一，直接覆盖
        ]
        # -ss 放在 -i 前面是“快速定位”，对音轨提取足够快；
        # 若放在 -i 后面则是逐帧解码到目标位置，慢但更精确。
        if start:
            cmd += ["-ss", f"{float(start):.3f}"]
        cmd += ["-i", str(self.video_path)]
        # -t 放在输入之后，表示从（定位后的）起点继续读取多少秒
        if duration is not None:
            cmd += ["-t", f"{float(duration):.3f}"]
        cmd += [
            "-map", "0:a:0",       # 只取第一条音轨
            "-vn",                 # 不要视频流
            "-sn",                 # 不要字幕流
            "-dn",                 # 不要数据流
            "-map_metadata", "-1", # 清除原视频的元数据（标题、拍摄时间等）
            "-ac", str(channels),  # 声道数
            "-ar", str(sample_rate),  # 采样率
            "-c:a", codec,         # 音频编码器
        ]
        # 有损格式才需要码率；WAV/FLAC 传 -b:a 没有意义
        if fmt in ("mp3", "m4a", "aac", "opus"):
            cmd += ["-b:a", bitrate]
        elif fmt == "ogg":
            # Vorbis 用质量系数（0~10），4 约等于中等质量
            cmd += ["-q:a", "4"]
        if audio_filter:
            cmd += ["-af", audio_filter]
        cmd.append(str(temp_path))

        # ---------- 6. 执行并校验 ----------
        try:
            result = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=3600,  # 防止异常文件导致进程永久挂起
                creationflags=_CREATE_NO_WINDOW,
            )
            if result.returncode != 0 or not temp_path.is_file():
                # 只保留最后 15 行错误，前面通常是无关的 banner/环境信息
                detail = _decode(result.stderr).strip().splitlines()
                detail_text = "\n".join(detail[-15:]) or "未知 FFmpeg 错误"
                raise AudioExtractionError(
                    f"音频分离失败（FFmpeg 返回 {result.returncode}）：\n{detail_text}"
                )
            if temp_path.stat().st_size == 0:
                raise AudioExtractionError("音频分离失败：输出文件大小为 0")

            # 原子替换：同一目录下 rename，不会出现“目标文件只写了一半”的状态
            os.replace(temp_path, final_path)
        finally:
            # 无论成功失败都清理临时文件；成功时它已经被 replace 掉，exists 为 False
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass

        # ---------- 7. 回读输出元数据 ----------
        # 不直接相信请求参数：FFmpeg 可能因编码器限制自动调整采样率/声道。
        output_info = probe_media(final_path, self.ffmpeg)
        return AudioFile(
            path=final_path,
            source=self.video_path,
            format=fmt,
            duration=output_info.duration or 0.0,
            sample_rate=output_info.sample_rate or sample_rate,
            channels=output_info.channels or channels,
            codec=output_info.audio_codec or codec,
            size_bytes=final_path.stat().st_size,
        )

    # 语义更直观的别名：video.extract_audio(...) 与 video.extract(...) 等价
    extract_audio = extract


if __name__ == "__main__":
    # 简单自测：python video_audio.py test.mp4
    # 输出到 output/test.mp3（目录不存在会自动创建）
    target = sys.argv[1] if len(sys.argv) > 1 else "test.mp4"
    converter = VideoAudioExtractor(target)
    result = converter.extract("output", overwrite=True)
    print(result)
