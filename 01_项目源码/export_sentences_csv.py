# -*- coding: utf-8 -*-
"""把修复后的段落 JSON 导出成老师截图里的 CSV 格式。

目标格式（没有表头）：

    学生,9720,11250,老师好。
    老师,13050,14100,同学们好，请坐。
    学生,14100,14650,好。

四列分别是：
    role,start_ms,end_ms,content

输入：
    output/test_paragraphs_repaired.json
        llm_repair.py --level paragraphs 的输出，保留每个 VAD 段落的
        原始开始/结束时间和修复后的角色、文本。

输出：
    output/test_processed_sentences.csv

说明：
- 老师截图里的“行”实际是按 VAD 段落来的，不是按句号再切一次；
  所以这里直接一行一个 paragraph，时间和内容能对上。
- 默认不写表头，因为老师截图里没有表头。
- 默认跳过 content 为空的纯噪声行；可用 --keep-empty 保留。
- 默认保留“未知”角色；可用 --drop-unknown 去掉。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Optional

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_DIR / "output" / "test_paragraphs_repaired.json"
DEFAULT_OUTPUT = PROJECT_DIR / "output" / "test_processed_sentences.csv"


def load_rows(path: Path) -> list:
    """读取 paragraphs 或 dialogues，返回按 index 排序的列表。"""
    if not path.is_file():
        raise FileNotFoundError(f"输入文件不存在：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("输入 JSON 顶层必须是对象")

    rows = data.get("paragraphs")
    if not isinstance(rows, list):
        rows = data.get("dialogues")
    if not isinstance(rows, list):
        raise ValueError("输入 JSON 缺少 paragraphs/dialogues 列表")

    # 按 index 排序，保证 CSV 顺序和时间顺序一致
    return sorted(rows, key=lambda item: int(item.get("index", 0)))


def export_csv(
    rows: list,
    output: Path,
    *,
    header: bool = False,
    keep_empty: bool = False,
    drop_unknown: bool = False,
    bom: bool = False,
) -> int:
    """写出 role,start_ms,end_ms,content 四列 CSV，返回写入行数。"""
    output.parent.mkdir(parents=True, exist_ok=True)
    encoding = "utf-8-sig" if bom else "utf-8"

    written = 0
    with output.open("w", encoding=encoding, newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        if header:
            writer.writerow(["role", "start_ms", "end_ms", "content"])

        for row in rows:
            role = str(row.get("role") or "未知").strip()
            content = str(row.get("content") or "").replace("\n", " ").strip()

            if drop_unknown and role == "未知":
                continue
            if not content and not keep_empty:
                continue

            start_ms = int(row.get("start_ms", 0) or 0)
            end_ms = int(row.get("end_ms", start_ms) or start_ms)
            writer.writerow([role, start_ms, end_ms, content])
            written += 1

    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="导出老师截图格式的 role,start_ms,end_ms,content CSV"
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="修复后的段落 JSON",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="输出 CSV 路径",
    )
    parser.add_argument(
        "--header",
        action="store_true",
        help="写入表头 role,start_ms,end_ms,content",
    )
    parser.add_argument(
        "--keep-empty",
        action="store_true",
        help="保留 content 为空的噪声行",
    )
    parser.add_argument(
        "--drop-unknown",
        action="store_true",
        help="不输出角色为“未知”的行",
    )
    parser.add_argument(
        "--bom",
        action="store_true",
        help="使用 utf-8-sig，方便 Excel 直接打开中文",
    )
    args = parser.parse_args(argv)

    try:
        rows = load_rows(Path(args.input).expanduser().resolve())
        output = Path(args.output).expanduser().resolve()
        count = export_csv(
            rows,
            output,
            header=args.header,
            keep_empty=args.keep_empty,
            drop_unknown=args.drop_unknown,
            bom=args.bom,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"导出失败：{exc}", file=sys.stderr)
        return 2

    print("CSV 已生成：")
    print(f"  文件：{output}")
    print(f"  行数：{count}")
    print("\n前 5 行预览：")
    with output.open("r", encoding="utf-8-sig" if args.bom else "utf-8") as file:
        for index, line in enumerate(file):
            if index >= 5:
                break
            print("  " + line.rstrip("\n"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
