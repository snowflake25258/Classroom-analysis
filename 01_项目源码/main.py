# -*- coding: utf-8 -*-
"""视频音频分离 + 语音转写命令行入口。

示例：
    python main.py test.mp4
    python main.py test.mp4 --transcribe
    python main.py test.mp4 --transcribe --provider iflytek
    python main.py test.mp4 -o output/lesson.mp3 --format mp3 --force

退出码：
    0  成功
    2  音频分离阶段失败（输入不存在、没有音轨、输出已存在等）
    3  转写阶段失败（鉴权、余额、网络等）
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

from asr import ASRError, IFlytekASR, QwenASR
from config import Settings, load_dotenv
from video_audio import VideoAudioExtractor, VideoAudioError


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。

    参数分为两组：
    - 音频分离：输入、输出、格式、采样率、截取区间；
    - 语音转写：--transcribe 打开，--provider 选择厂商。
    """
    parser = argparse.ArgumentParser(
        description="从视频中分离音频并保存；可选调用阿里云或讯飞进行语音转写。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ---------- 输入/输出 ----------
    parser.add_argument("video", nargs="?", default="test.mp4", help="输入视频文件")
    parser.add_argument("-o", "--output", help="输出音频文件或目录（默认 output/<视频名>.mp3）")
    parser.add_argument(
        "--format",
        default=None,
        choices=("mp3", "wav", "flac", "m4a", "aac", "ogg", "opus"),
        help="输出音频格式（默认 mp3，或按 --output 的后缀推断）",
    )

    # ---------- 音频参数 ----------
    parser.add_argument("--sample-rate", type=int, default=16000, help="采样率")
    parser.add_argument("--channels", type=int, default=1, help="声道数")
    parser.add_argument("--bitrate", default="64k", help="有损格式码率")
    parser.add_argument("--start", type=float, help="从第几秒开始截取")
    parser.add_argument("--duration", type=float, help="截取时长（秒）")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的输出文件")

    # ---------- 转写参数 ----------
    parser.add_argument("--transcribe", action="store_true", help="分离后继续做语音转写")
    parser.add_argument(
        "--provider",
        default="aliyun",
        choices=("aliyun", "iflytek"),
        help="转写服务：aliyun=阿里云百炼 Qwen-ASR，iflytek=讯飞录音文件转写",
    )
    parser.add_argument("--language", help="语种：阿里云 zh/en…，讯飞 cn/en…（默认自动）")
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=120.0,
        help="阿里云转写切片长度（秒），仅对 aliyun 生效",
    )
    parser.add_argument("--transcript", help="转写文本输出路径（默认与音频同名 .txt）")

    # ---------- 调试 ----------
    parser.add_argument("--debug", action="store_true", help="出错时打印完整堆栈")
    return parser


def _resolve_default_output(video: Path, fmt: str) -> Path:
    """默认输出到项目目录下的 output/，避免把音频写得到处都是。

    例如 video=D:\\...\\test.mp4, fmt=mp3
    返回 D:\\...\\ai语音转化\\output\\test.mp3。
    """
    return Path(__file__).resolve().parent / "output" / f"{video.stem}.{fmt}"


def _run_asr(audio_path: Path, args, settings: Settings):
    """根据 --provider 创建对应客户端并执行转写。

    单独抽成函数，便于以后增加第三个厂商，或在测试中替换。
    """
    provider = args.provider
    language = args.language

    if provider == "aliyun":
        # 阿里云走 OpenAI 兼容接口；chunk_seconds 控制自动切片长度
        settings.require_dashscope()
        client = QwenASR(
            api_key=settings.dashscope_api_key,
            base_url=settings.dashscope_base_url,
            model=settings.qwen_asr_model,
            chunk_seconds=args.chunk_seconds,
        )

        def progress(done: int, total: int) -> None:
            # flush=True 让 PyCharm/终端实时看到进度，而不是结束后一次性输出
            print(f"  转写进度：{done}/{total} 段", flush=True)

        return client.transcribe(
            audio_path,
            language=language or "zh",
            progress=progress,
        )

    # 讯飞：长音频一次上传，轮询结果
    settings.require_iflytek()
    client = IFlytekASR(
        app_id=settings.iflytek_app_id,
        secret_key=settings.iflytek_secret_key,
        base_url=settings.iflytek_base_url,
    )
    return client.transcribe(
        audio_path,
        language=language or "cn",
        progress=lambda message: print(f"  {message}", flush=True),
    )


def main(argv=None) -> int:
    """命令行主流程，返回进程退出码。"""
    # 先加载 .env，保证后续 Settings.load() 能读到配置
    load_dotenv()
    args = build_parser().parse_args(argv)

    # 相对路径按“当前工作目录”解析（PyCharm 默认就是项目根目录）
    video = Path(args.video).expanduser()
    if not video.is_absolute():
        video = Path.cwd() / video

    # ---------- 阶段 1：分离音频 ----------
    try:
        fmt = args.format or "mp3"
        output = (
            Path(args.output).expanduser()
            if args.output
            else _resolve_default_output(video, fmt)
        )
        converter = VideoAudioExtractor(video, overwrite=args.force)
        audio = converter.extract(
            output,
            # 没显式传 --format 时让 extract() 按输出后缀推断；
            # 显式传了则要求后缀与格式一致，不一致会报错。
            format=args.format,
            sample_rate=args.sample_rate,
            channels=args.channels,
            bitrate=args.bitrate,
            start=args.start,
            duration=args.duration,
            overwrite=args.force,
        )
    except (VideoAudioError, FileExistsError, ValueError) as exc:
        print(f"音频分离失败：{exc}", file=sys.stderr)
        if args.debug:
            traceback.print_exc()
        return 2

    # 输出摘要，方便确认参数是否符合预期
    print("音频已保存：")
    print(f"  文件：{audio.path}")
    print(f"  格式：{audio.format} / {audio.codec}")
    print(f"  时长：{audio.duration:.2f} 秒")
    print(f"  参数：{audio.sample_rate} Hz / {audio.channels} 声道")
    print(f"  大小：{audio.size_mb} MB")

    # 没要求转写就直接结束，避免误产生 API 费用
    if not args.transcribe:
        print("\n提示：加 --transcribe 可继续做语音转写。")
        return 0

    # ---------- 阶段 2：语音转写 ----------
    try:
        settings = Settings.load()
        print(f"\n开始转写（{args.provider}）…")
        result = _run_asr(audio.path, args, settings)
    except (ASRError, RuntimeError, ValueError) as exc:
        print(f"\n转写失败：{exc}", file=sys.stderr)
        if args.debug:
            traceback.print_exc()
        # 转写失败不影响已经生成好的音频，明确告诉用户文件还在
        print(f"音频文件已保留：{audio.path}", file=sys.stderr)
        return 3

    # ---------- 阶段 3：保存文本 ----------
    transcript_path = (
        Path(args.transcript).expanduser()
        if args.transcript
        else audio.path.with_suffix(".txt")
    )
    result.save(transcript_path)
    print(f"\n转写完成，共 {result.char_count} 字：{transcript_path}")
    if result.text:
        # 控制台只预览前 300 字，完整内容在 txt 文件里
        preview = result.text[:300].replace("\n", " ")
        print(f"预览：{preview}{'…' if len(result.text) > 300 else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
