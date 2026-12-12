# -*- coding: utf-8 -*-
"""把修复后的对话 JSON 导出成老师最新要求的 3 列 CSV。

目标格式（带表头）：

    时间,角色,内容
    00:07,老师,立正
    00:08,学生,立. 老师好，早，好。
    00:13,老师,好，同学们好，请坐。本节课呢我们来学习随机事件。

字段：
    时间   = 该轮对话开始时间，格式 MM:SS（超过 1 小时用 HH:MM:SS）
    角色   = 老师 / 学生 / 未知
    内容   = 修复后的对话文本

输入默认：
    output/test_dialogue_repaired.json
输出默认：
    output/test_dialogue.csv

如果要用段落级数据（一行一个 VAD 段落），加：
    python export_dialogue_csv.py --level paragraphs
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_DIR / "output" / "test_dialogue_repaired.json"
DEFAULT_OUTPUT = PROJECT_DIR / "output" / "test_dialogue.csv"


def ms_to_clock(ms) -> str:
    """毫秒 -> 00:07 / 01:23 / 1:02:03 这样的时间字符串。

    老师截图里 7850ms 显示为 00:07，所以这里按“秒”向下取整。
    """
    try:
        total_seconds = max(0, int(float(ms) // 1000))
    except (TypeError, ValueError):
        total_seconds = 0
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def load_rows(path: Path, level: str = "dialogues") -> list:
    """读取修复后的 dialogues 或 paragraphs，按 index 排序。"""
    if not path.is_file():
        raise FileNotFoundError(f"输入文件不存在：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("输入 JSON 顶层必须是对象")

    rows = data.get(level)
    if not isinstance(rows, list):
        # 如果指定的粒度不存在，自动尝试另一种，方便直接复用
        other = "paragraphs" if level == "dialogues" else "dialogues"
        rows = data.get(other)
        if not isinstance(rows, list):
            raise ValueError(f"输入 JSON 缺少 {level}/{other} 列表")

    return sorted(rows, key=lambda item: int(item.get("index", 0)))


def export_csv(
    rows: list,
    output: Path,
    *,
    drop_unknown: bool = False,
    bom: bool = False,
) -> int:
    """写出 时间,角色,内容 三列 CSV，返回数据行数。"""
    output.parent.mkdir(parents=True, exist_ok=True)
    encoding = "utf-8-sig" if bom else "utf-8"

    written = 0
    with output.open("w", encoding=encoding, newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["时间", "角色", "内容"])

        for row in rows:
            role = str(row.get("role") or "未知").strip()
            content = str(row.get("content") or "").replace("\n", " ").strip()
            if drop_unknown and role == "未知":
                continue
            if not content:
                continue

            start_ms = row.get("start_ms", 0)
            writer.writerow([ms_to_clock(start_ms), role, content])
            written += 1

    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="把修复后的对话 JSON 导出成 时间,角色,内容 三列 CSV"
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="修复后的对话/段落 JSON",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="输出 CSV 路径",
    )
    parser.add_argument(
        "--level",
        choices=("dialogues", "paragraphs"),
        default="dialogues",
        help="dialogues=按对话轮次；paragraphs=按 VAD 段落",
    )
    parser.add_argument(
        "--drop-unknown",
        action="store_true",
        help="不输出角色为“未知”的行",
    )
    parser.add_argument(
        "--bom",
        action="store_true",
        help="使用 utf-8-sig，方便 Excel 打开中文",
    )
    args = parser.parse_args(argv)

    try:
        rows = load_rows(Path(args.input).expanduser().resolve(), args.level)
        output = Path(args.output).expanduser().resolve()
        count = export_csv(
            rows,
            output,
            drop_unknown=args.drop_unknown,
            bom=args.bom,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"导出失败：{exc}", file=sys.stderr)
        return 2

    print("CSV 已生成：")
    print(f"  文件：{output}")
    print(f"  数据行数：{count}")
    print("\n前 6 行预览：")
    with output.open("r", encoding="utf-8-sig" if args.bom else "utf-8") as file:
        for index, line in enumerate(file):
            if index >= 6:
                break
            print("  " + line.rstrip("\n"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
