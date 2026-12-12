# -*- coding: utf-8 -*-
"""把 discourse_analyzer.py 的结果打印成老师截图里的汇总表。

输入默认：
    output/analysis/discourse_summary.json

运行：
    python discourse_summary.py
    python discourse_summary.py --elapsed 912

输出示例：
    课堂话语功能分类统计    耗时 912s
    总轮次 122 | 正则过滤 12 | 送模型 110 | 有效分类 87 | 模型判定跳过 23 | 无法解析 0 | 调用失败 0
    ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_DIR / "output" / "analysis" / "discourse_summary.json"

CATEGORY_ORDER = ["知识理解", "表达交流", "实践应用", "创造迁移"]
SUBCATEGORY_ORDER = [
    "观察记忆",
    "概括理解",
    "说明论证",
    "经历经验",
    "主观看法",
    "情感态度",
    "分析计算",
    "推测解释",
    "简单问题解决",
    "综合问题解决",
    "猜想探究",
    "发现创新",
]
SUBCATEGORY_TO_CATEGORY = {
    "观察记忆": "知识理解",
    "概括理解": "知识理解",
    "说明论证": "知识理解",
    "经历经验": "表达交流",
    "主观看法": "表达交流",
    "情感态度": "表达交流",
    "分析计算": "实践应用",
    "推测解释": "实践应用",
    "简单问题解决": "实践应用",
    "综合问题解决": "创造迁移",
    "猜想探究": "创造迁移",
    "发现创新": "创造迁移",
}
BENCHMARK = {
    "知识理解": 76,
    "表达交流": 12,
    "实践应用": 0,
    "创造迁移": 12,
}


def load_summary(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"找不到分析结果：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("汇总 JSON 顶层必须是对象")
    return data


def print_table(data: dict, elapsed: float) -> None:
    total = int(data.get("total", 0))
    valid = int(data.get("valid", 0))
    skipped = int(data.get("skipped", 0))
    unclassified = int(data.get("unclassified", 0))

    # 老师版本有“正则过滤/送模型”；我们默认没有前置正则过滤，
    # 所以正则过滤为 0，送模型等于总轮次。
    regex_filtered = int(data.get("regex_filtered", 0))
    sent_to_model = int(data.get("sent_to_model", total))
    failed = int(data.get("call_failed", 0))

    print("=" * 62)
    print(f"课堂话语功能分类统计    耗时 {elapsed:g}s")
    print(
        f"总轮次 {total} | 正则过滤 {regex_filtered} | 送模型 {sent_to_model} | "
        f"有效分类 {valid} | 模型判定跳过 {skipped} | 无法解析 {unclassified} | 调用失败 {failed}"
    )
    print()
    print("【小类频次】（占比按有效分类数计）")

    sub_counts = data.get("subcategory_counts", {})
    sub_ratios = data.get("subcategory_ratios", {})
    for name in SUBCATEGORY_ORDER:
        label = f"{SUBCATEGORY_TO_CATEGORY[name]}-{name}"
        count = int(sub_counts.get(name, 0))
        ratio = float(sub_ratios.get(name, 0.0))
        print(f"{label:<16}{count:>3} 次  {ratio:>5.1f}%")

    print()
    print("【一级指标 vs 优质课堂基准】")
    cat_counts = data.get("category_counts", {})
    cat_ratios = data.get("category_ratios", {})
    for name in CATEGORY_ORDER:
        count = int(cat_counts.get(name, 0))
        actual = float(cat_ratios.get(name, 0.0))
        base = BENCHMARK[name]
        diff = actual - base
        print(
            f"{name}  {count:>3} 次  实际 {actual:>5.1f}%  "
            f"基准 {base:>3}%  差值 {diff:+.1f}"
        )

    print()
    print("进程已结束，退出代码为 0")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="打印课堂话语功能分类汇总表"
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="discourse_summary.json 路径",
    )
    parser.add_argument(
        "--elapsed",
        type=float,
        default=None,
        help="耗时（秒）；不传则读取 JSON 中的 elapsed_seconds",
    )
    args = parser.parse_args(argv)

    try:
        data = load_summary(Path(args.input).expanduser().resolve())
        elapsed = (
            args.elapsed
            if args.elapsed is not None
            else float(data.get("elapsed_seconds", 0) or 0)
        )
        print_table(data, elapsed)
        return 0
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"读取失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
