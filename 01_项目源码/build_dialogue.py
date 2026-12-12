# -*- coding: utf-8 -*-
"""根据讯飞 LFASR 的 result，生成“完整对话”JSON。

输入：
    output/test_result.json       # audio_to_data.py 保存的讯飞原始返回

输出：
    output/test_dialogue.json     # 含对话时间、对话内容、对话角色

输出结构分两层：

1. paragraphs：讯飞返回的每个 VAD 段落，保留逐字时间戳；
2. dialogues：把连续同一角色、且间隔不超过 max_gap_ms 的段落合并成
   一轮对话，适合直接阅读或交给下游做对话分析。

为什么同时保留两层：
- 讯飞 roleType=0 时，spk 通常都是“段落-0”，真正的说话人分离需要
  账号开通 roleType=1；paragraphs 保留原始数据，dialogues 负责可读性。
- 逐字时间戳 wb/we 是相对段落起点的“帧数”（1 帧 = 10ms），
  本文件会同时给出绝对毫秒和格式化时间，避免误用。

命令行：
    python build_dialogue.py
    python build_dialogue.py output/test_result.json -o output/test_dialogue.json
    python build_dialogue.py --max-gap-ms 3000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# 句末/停顿标点：拼接两段文本时，如果前一段已经以这些字符结尾，
# 就不再额外补逗号，避免出现“。，”“，，”这类重复标点。
_PUNCTUATION = "。！？!?；;，,、"


def ms_to_time(ms: Any) -> str:
    """把毫秒整数格式化为 HH:MM:SS.mmm。

    例如 7850 -> "00:00:07.850"。
    """
    try:
        total = max(0, int(round(float(ms))))
    except (TypeError, ValueError):
        total = 0
    hours, remainder = divmod(total, 3600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def _as_int(value: Any, default: int = 0) -> int:
    """把讯飞返回的字符串/数字时间安全转成 int。"""
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return default


def _load_json(path: Path) -> dict:
    """读取 UTF-8 JSON，并检查顶层结构。"""
    if not path.is_file():
        raise FileNotFoundError(f"输入文件不存在：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("输入 JSON 顶层必须是对象")
    return data


def _get_order_data(result: dict) -> tuple:
    """从讯飞 result 中取出 content 和解析后的 orderResult。

    orderResult 在讯飞返回里是“JSON 字符串”，需要再 json.loads 一次。

    返回：
        (content, order_data)
    """
    content = result.get("content")
    if not isinstance(content, dict):
        raise ValueError("result 中缺少 content 对象")

    order_result = content.get("orderResult")
    if not order_result:
        raise ValueError("content 中缺少 orderResult")

    if isinstance(order_result, str):
        order_data = json.loads(order_result)
    elif isinstance(order_result, dict):
        order_data = order_result
    else:
        raise ValueError("orderResult 类型不是字符串或对象")

    if not isinstance(order_data, dict):
        raise ValueError("orderResult 解析后不是对象")
    return content, order_data


def _iter_words(st: dict, para_start_ms: int, role: str) -> list:
    """提取一个段落中的逐字信息。

    讯飞结构：
        st.rt[].ws[].cw[0].w
    其中：
        wb / we 是相对段落起点的帧号，1 帧 = 10ms；
        绝对时间 = 段落 begin + 帧号 * 10。
    """
    words = []
    for rt in st.get("rt") or []:
        if not isinstance(rt, dict):
            continue
        for ws in rt.get("ws") or []:
            if not isinstance(ws, dict):
                continue
            candidates = ws.get("cw") or []
            if not candidates or not isinstance(candidates[0], dict):
                continue

            text = candidates[0].get("w", "")
            if text is None:
                continue
            text = str(text)
            if not text:
                continue

            # wb/we 是相对段落的帧号；转成毫秒后再加上段落起点
            frame_start = _as_int(ws.get("wb"), 0)
            frame_end = _as_int(ws.get("we"), frame_start)
            relative_start_ms = frame_start * 10
            relative_end_ms = frame_end * 10
            start_ms = para_start_ms + relative_start_ms
            end_ms = para_start_ms + relative_end_ms
            if end_ms < start_ms:
                end_ms = start_ms

            words.append(
                {
                    "text": text,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "start_time": ms_to_time(start_ms),
                    "end_time": ms_to_time(end_ms),
                    # 保留相对时间/帧号，方便和讯飞原始字段对照
                    "relative_start_ms": relative_start_ms,
                    "relative_end_ms": relative_end_ms,
                    "frame_start": frame_start,
                    "frame_end": frame_end,
                    "role": role,
                    "spk": role,
                }
            )
    return words


def extract_paragraphs(result: dict) -> tuple:
    """从 result 中提取段落列表。

    优先使用 lattice2（未做顺滑的原始结果，含 spk 和逐字时间），
    没有时退回 lattice。

    返回：
        (paragraphs, order_info)
    """
    content, order_data = _get_order_data(result)
    order_info = content.get("orderInfo") or {}

    segments = order_data.get("lattice2") or order_data.get("lattice") or []
    if not isinstance(segments, list):
        raise ValueError("orderResult 中没有 lattice2/lattice 列表")

    paragraphs = []
    for segment in segments:
        if not isinstance(segment, dict):
            continue

        # 段落起止时间，单位毫秒
        begin_ms = _as_int(segment.get("begin"), 0)
        end_ms = _as_int(segment.get("end"), begin_ms)

        # json_1best 可能是 dict，也可能是 JSON 字符串
        best = segment.get("json_1best")
        if isinstance(best, str):
            try:
                best = json.loads(best)
            except json.JSONDecodeError:
                continue
        if not isinstance(best, dict):
            continue
        st = best.get("st") or {}
        if not isinstance(st, dict):
            continue

        # 某些返回的 begin/end 在 json_1best.st 里，做兜底
        if not begin_ms:
            begin_ms = _as_int(st.get("bg"), 0)
        if not end_ms:
            end_ms = _as_int(st.get("ed"), begin_ms)

        # 说话人/角色：优先 segment.spk，其次 st.rl
        role = str(segment.get("spk") or st.get("rl") or "unknown")

        words = _iter_words(st, begin_ms, role)
        if not words:
            continue

        # 段落文本由逐字结果拼接；比直接取某个字段更可靠
        text = "".join(word["text"] for word in words).strip()
        if not text:
            continue

        # 如果段落 end 缺失/异常，用最后一个词的结束时间兜底
        if end_ms <= begin_ms:
            end_ms = max(word["end_ms"] for word in words)

        paragraphs.append(
            {
                "index": len(paragraphs) + 1,
                "role": role,
                "spk": role,
                "start_ms": begin_ms,
                "end_ms": end_ms,
                "duration_ms": max(0, end_ms - begin_ms),
                "start_time": ms_to_time(begin_ms),
                "end_time": ms_to_time(end_ms),
                "content": text,
                # 兼容老师截图里的字段名
                "paragraph_text": text,
                "char_count": len(text),
                "words": words,
            }
        )

    return paragraphs, order_info


def _join_text(left: str, right: str) -> str:
    """拼接两段对话文本，尽量不制造重复标点。"""
    left = (left or "").strip()
    right = (right or "").strip()
    if not left:
        return right
    if not right:
        return left
    if left[-1] in _PUNCTUATION or right[0] in _PUNCTUATION:
        return left + right
    return left + "，" + right


def merge_dialogues(paragraphs: list, *, max_gap_ms: int = 2000) -> list:
    """把段落合并成对话轮次。

    合并条件：
    1. 角色相同；
    2. 与上一段的间隔不超过 max_gap_ms（0 表示不按间隔切分）。

    每个 dialogue 保留该轮第一段的开始时间和最后一段的结束时间。
    """
    dialogues = []
    for para in paragraphs:
        role = para["role"]
        start_ms = para["start_ms"]
        end_ms = para["end_ms"]

        need_new = (
            not dialogues
            or dialogues[-1]["role"] != role
            or (
                max_gap_ms > 0
                and start_ms - dialogues[-1]["end_ms"] > max_gap_ms
            )
        )

        if need_new:
            dialogues.append(
                {
                    "index": len(dialogues) + 1,
                    "role": role,
                    "spk": role,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "duration_ms": max(0, end_ms - start_ms),
                    "start_time": ms_to_time(start_ms),
                    "end_time": ms_to_time(end_ms),
                    "content": para["content"],
                    "char_count": len(para["content"]),
                    "paragraph_indices": [para["index"]],
                }
            )
        else:
            current = dialogues[-1]
            current["content"] = _join_text(current["content"], para["content"])
            current["end_ms"] = max(current["end_ms"], end_ms)
            current["duration_ms"] = max(0, current["end_ms"] - current["start_ms"])
            current["end_time"] = ms_to_time(current["end_ms"])
            current["char_count"] = len(current["content"])
            current["paragraph_indices"].append(para["index"])

    return dialogues


def build_dialogue_payload(
    result: dict,
    *,
    source: str = "",
    max_gap_ms: int = 2000,
) -> dict:
    """把讯飞 result 转换成完整的对话 JSON 对象。"""
    paragraphs, order_info = extract_paragraphs(result)
    if not paragraphs:
        raise ValueError("没有解析出任何段落，请检查 orderResult")

    dialogues = merge_dialogues(paragraphs, max_gap_ms=max_gap_ms)

    # 音频真实时长：优先用 orderInfo.realDuration，否则用最后一段的结束时间
    duration_ms = _as_int(order_info.get("realDuration"), 0)
    if not duration_ms:
        duration_ms = max(p["end_ms"] for p in paragraphs)

    return {
        "source": source,
        "order_id": order_info.get("orderId"),
        "duration_ms": duration_ms,
        "duration_time": ms_to_time(duration_ms),
        "paragraph_count": len(paragraphs),
        "dialogue_count": len(dialogues),
        "roles": sorted({p["role"] for p in paragraphs}),
        "max_gap_ms": max_gap_ms,
        "dialogues": dialogues,
        "paragraphs": paragraphs,
    }


def build_from_file(
    input_path,
    *,
    max_gap_ms: int = 2000,
) -> dict:
    """从 result JSON 文件生成对话 JSON 对象。"""
    path = Path(input_path).expanduser().resolve()
    result = _load_json(path)
    return build_dialogue_payload(
        result,
        source=str(path),
        max_gap_ms=max_gap_ms,
    )


def main(argv=None) -> int:
    """命令行入口。"""
    parser = argparse.ArgumentParser(
        description="把讯飞 LFASR 的 result 转成含时间、内容、角色的对话 JSON"
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="output/test_result.json",
        help="讯飞原始 result JSON 路径",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="output/test_dialogue.json",
        help="输出对话 JSON 路径",
    )
    parser.add_argument(
        "--max-gap-ms",
        type=int,
        default=2000,
        help="同一角色两段间隔超过该毫秒数时，切分为新的一轮对话；0 表示不按间隔切分",
    )
    args = parser.parse_args(argv)

    try:
        payload = build_from_file(args.input, max_gap_ms=args.max_gap_ms)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"生成对话 JSON 失败：{exc}", file=sys.stderr)
        return 2

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("对话 JSON 已生成：")
    print(f"  文件：{output.resolve()}")
    print(f"  音频时长：{payload['duration_time']}")
    print(f"  段落数：{payload['paragraph_count']}")
    print(f"  对话轮数：{payload['dialogue_count']}")
    print(f"  角色：{', '.join(payload['roles'])}")
    print("\n前 3 轮预览：")
    for dialogue in payload["dialogues"][:3]:
        content = dialogue["content"]
        preview = content[:120] + ("…" if len(content) > 120 else "")
        print(
            f"  [{dialogue['start_time']} - {dialogue['end_time']}] "
            f"{dialogue['role']}：{preview}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
