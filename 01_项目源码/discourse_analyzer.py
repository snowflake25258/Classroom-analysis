# -*- coding: utf-8 -*-
"""课堂话语形式分类、清洗与频次统计。

对应老师截图里的 DiscourseAnalyzer：
- 读取对话 CSV；
- 逐句调用 Qwen，把句子分到 12 个小类；
- 用正则/字符串匹配清洗模型输出；
- 统计一级指标（知识理解/表达交流/实践应用/创造迁移）和二级指标频次；
- 生成句子级 CSV、汇总 JSON、Markdown 报告和对比图。

运行：
    python discourse_analyzer.py --limit 10      # 先试 10 句
    python discourse_analyzer.py                 # 全部分类
    python discourse_analyzer.py --model qwen3.8-max

输出目录：
    output/analysis/
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Optional

import requests

from config import Settings

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_DIR / "output" / "test_processed_sentences.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output" / "analysis"
DEFAULT_PROMPT = PROJECT_DIR / "prompts" / "discourse_classification_prompt.md"
CACHE_PATH = DEFAULT_OUTPUT_DIR / "discourse_cache.json"


# 所有小类及其对应的大类（与老师截图一致）
SUBCATEGORIES = {
    # 知识理解
    "观察记忆": "知识理解",
    "概括理解": "知识理解",
    "说明论证": "知识理解",
    # 表达交流
    "经历经验": "表达交流",
    "主观看法": "表达交流",
    "情感态度": "表达交流",
    # 实践应用
    "分析计算": "实践应用",
    "推测解释": "实践应用",
    "简单问题解决": "实践应用",
    # 创造迁移
    "综合问题解决": "创造迁移",
    "猜想探究": "创造迁移",
    "发现创新": "创造迁移",
}

# 一级指标顺序固定，画图时不会乱
CATEGORY_ORDER = ["知识理解", "表达交流", "实践应用", "创造迁移"]
SUBCATEGORY_ORDER = list(SUBCATEGORIES.keys())

# 老师给的优质课堂一级指标基准（百分比）
BENCHMARK_RATIOS = {
    "知识理解": 76,
    "表达交流": 12,
    "实践应用": 0,
    "创造迁移": 12,
}

# 模型明确表示“跳过”的常见输出
SKIP_WORDS = ("跳过", "无需分类", "不分类", "忽略", "skip", "无有效内容")
UNKNOWN_WORDS = ("未分类", "无法分类", "无法判断", "unknown")

CACHE: dict = {}


class DiscourseError(Exception):
    """话语分析异常。"""


def load_prompt(path: Path) -> str:
    """读取提示词文件，只取“你是一个专业...”开始的正文。"""
    if not path.is_file():
        raise FileNotFoundError(f"提示词文件不存在：{path}")
    text = path.read_text(encoding="utf-8").strip()
    marker = "你是一个专业"
    index = text.find(marker)
    if index >= 0:
        text = text[index:]
    if not text:
        raise ValueError("提示词为空")
    return text


def _time_to_ms(value: str) -> int:
    """把 00:07 或 00:00:07 转成毫秒；纯数字按毫秒处理。"""
    text = str(value or "").strip()
    if not text:
        return 0
    if text.isdigit():
        return int(text)
    parts = text.split(":")
    try:
        parts = [int(part) for part in parts]
    except ValueError:
        return 0
    if len(parts) == 2:
        minutes, seconds = parts
        return (minutes * 60 + seconds) * 1000
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return (hours * 3600 + minutes * 60 + seconds) * 1000
    return 0


def _ms_to_mmss(ms: int) -> str:
    """毫秒 -> MM:SS。"""
    total = max(0, int(ms)) // 1000
    minutes, seconds = divmod(total, 60)
    return f"{minutes:02d}:{seconds:02d}"


def load_sentences(path: Path, limit: Optional[int] = None) -> list:
    """读取对话 CSV，兼容有表头/无表头的 3 列或 4 列格式。

    支持：
        时间,角色,内容
        角色,start_ms,end_ms,内容
    """
    if not path.is_file():
        raise FileNotFoundError(f"输入文件不存在：{path}")

    text = path.read_text(encoding="utf-8-sig")
    rows = list(csv.reader(text.splitlines()))
    if not rows:
        return []

    first = [cell.strip() for cell in rows[0]]
    has_header = any(
        cell in ("时间", "角色", "内容", "role", "content", "spk")
        for cell in first
    )
    data_rows = rows[1:] if has_header else rows

    sentences = []
    for raw in data_rows:
        if not raw or not any(cell.strip() for cell in raw):
            continue
        raw = [cell.strip() for cell in raw]

        if has_header:
            header_map = {name: idx for idx, name in enumerate(first)}
            time_text = raw[header_map.get("时间", 0)] if len(raw) > 0 else ""
            role = raw[header_map.get("角色", 1)] if len(raw) > 1 else "未知"
            content = raw[header_map.get("内容", 2)] if len(raw) > 2 else ""
            start_ms = _time_to_ms(time_text)
            end_ms = start_ms
        elif len(raw) >= 4:
            # 无表头四列：角色,start_ms,end_ms,内容
            role = raw[0]
            start_ms = _time_to_ms(raw[1])
            end_ms = _time_to_ms(raw[2])
            content = raw[3]
        else:
            # 无表头三列：时间,角色,内容
            start_ms = _time_to_ms(raw[0])
            end_ms = start_ms
            role = raw[1] if len(raw) > 1 else "未知"
            content = raw[2] if len(raw) > 2 else ""

        content = content.strip()
        if not content:
            continue
        sentences.append(
            {
                "index": len(sentences) + 1,
                "time": _ms_to_mmss(start_ms),
                "role": role or "未知",
                "content": content,
                "start_ms": start_ms,
                "end_ms": end_ms,
            }
        )
        if limit and len(sentences) >= limit:
            break

    return sentences


def clean_category(raw: str) -> str:
    """从模型输出中提取规范的小类名称。

    模型可能返回：
        [推测解释]
        “推测解释”
        分类：推测解释
        说明论证。
    这里先去掉括号/引号/标点，再按出现位置匹配 12 个小类。
    """
    text = str(raw or "").strip()
    if not text:
        # 模型对问候/指令类句子经常直接返回空字符串；
        # 这种空输出按“跳过”处理，不参与有效分类统计。
        return "跳过"

    lower = text.lower()
    if any(word.lower() in lower for word in SKIP_WORDS):
        return "跳过"
    if any(word.lower() in lower for word in UNKNOWN_WORDS):
        return "未分类"

    # 去掉常见包裹符号，保留中文和字母
    cleaned = re.sub(r"[\[\]【】()（）\"'“”‘’`*#：:，,。！？!?\s]", "", text)

    # 按出现位置找第一个小类；同位置取更长的名称，避免子串误匹配
    matches = []
    for name in SUBCATEGORIES:
        pos = cleaned.find(name)
        if pos >= 0:
            matches.append((pos, -len(name), name))
    if matches:
        return sorted(matches)[0][2]

    # 如果只返回了大类名，归到“未分类”，不硬猜小类
    return "未分类"


def _cache_key(role: str, content: str) -> str:
    """按角色+内容生成缓存 key，避免重复调用模型。"""
    return hashlib.sha1(f"{role}\n{content}".encode("utf-8")).hexdigest()


def category_for(subcategory: str) -> str:
    """小类 -> 大类；跳过/未分类保持原样，避免统计时混淆。"""
    if subcategory in ("跳过", "未分类"):
        return subcategory
    return SUBCATEGORIES.get(subcategory, "未分类")


def classify_sentence(
    *,
    role: str,
    content: str,
    system_prompt: str,
    api_key: str,
    base_url: str,
    model: str,
    timeout: int = 120,
) -> tuple:
    """调用模型分类一句，返回 (原始输出, 清洗后小类, 大类)。"""
    key = _cache_key(role, content)
    if key in CACHE:
        raw = CACHE[key].get("raw", "")
        sub = CACHE[key].get("subcategory") or clean_category(raw)
        return raw, sub, category_for(sub)

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"角色：{role}\n内容：{content}",
            },
        ],
        "temperature": 0.0,
        "max_tokens": 64,
        "stream": False,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_error = None
    for attempt in range(3):
        try:
            response = requests.post(
                base_url.rstrip("/") + "/chat/completions",
                headers=headers,
                json=payload,
                timeout=timeout,
            )
        except requests.RequestException as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(2 ** attempt)
                continue
            raise DiscourseError(f"分类请求失败：{exc}") from exc

        if response.status_code == 200:
            data = response.json()
            choices = data.get("choices") or []
            raw = ""
            if choices:
                raw = str((choices[0].get("message") or {}).get("content") or "").strip()
            sub = clean_category(raw)
            CACHE[key] = {"raw": raw, "subcategory": sub}
            return raw, sub, category_for(sub)

        if response.status_code in (429, 500, 502, 503, 504) and attempt < 2:
            last_error = DiscourseError(
                f"模型暂时失败（HTTP {response.status_code}）：{response.text[:200]}"
            )
            time.sleep(2 ** attempt)
            continue

        raise DiscourseError(
            f"分类失败（HTTP {response.status_code}）：{response.text[:300]}"
        )

    raise DiscourseError(f"分类失败：{last_error}")


def load_cache() -> None:
    """载入本地缓存，支持断点重跑。"""
    global CACHE
    if CACHE_PATH.is_file():
        try:
            CACHE = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            CACHE = {}
    else:
        CACHE = {}


def save_cache() -> None:
    """保存缓存。"""
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(
        json.dumps(CACHE, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def summarize(results: list) -> dict:
    """统计小类/大类频次和占比。"""
    valid = [r for r in results if r["subcategory"] not in ("跳过", "未分类")]
    total_valid = len(valid)

    sub_counts = Counter(r["subcategory"] for r in valid)
    cat_counts = Counter(r["category"] for r in valid)

    sub_ratios = {
        name: round(sub_counts.get(name, 0) / total_valid * 100, 1)
        if total_valid
        else 0.0
        for name in SUBCATEGORY_ORDER
    }
    cat_ratios = {
        name: round(cat_counts.get(name, 0) / total_valid * 100, 1)
        if total_valid
        else 0.0
        for name in CATEGORY_ORDER
    }

    return {
        "total": len(results),
        "valid": total_valid,
        "skipped": sum(1 for r in results if r["subcategory"] == "跳过"),
        "unclassified": sum(1 for r in results if r["subcategory"] == "未分类"),
        "subcategory_counts": {name: sub_counts.get(name, 0) for name in SUBCATEGORY_ORDER},
        "subcategory_ratios": sub_ratios,
        "category_counts": {name: cat_counts.get(name, 0) for name in CATEGORY_ORDER},
        "category_ratios": cat_ratios,
        "benchmark_ratios": BENCHMARK_RATIOS,
    }


def write_csv(results: list, path: Path) -> None:
    """写出句子级分类 CSV。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["序号", "时间", "角色", "内容", "原始分类", "清洗后分类", "大类"])
        for item in results:
            writer.writerow(
                [
                    item["index"],
                    item["time"],
                    item["role"],
                    item["content"],
                    item["raw"],
                    item["subcategory"],
                    item["category"],
                ]
            )


def write_report(summary: dict, results: list, path: Path, model: str) -> None:
    """写出 Markdown 报告，便于截图/提交。"""
    lines = [
        "# 课堂话语形式分类统计",
        "",
        f"- 模型：`{model}`",
        f"- 总句子数：{summary['total']}",
        f"- 有效分类：{summary['valid']}",
        f"- 跳过：{summary['skipped']}",
        f"- 未分类：{summary['unclassified']}",
        "",
        "## 一级指标",
        "",
        "| 指标 | 当前频次 | 当前占比 | 优质课堂基准 |",
        "|---|---:|---:|---:|",
    ]
    for name in CATEGORY_ORDER:
        lines.append(
            f"| {name} | {summary['category_counts'][name]} | "
            f"{summary['category_ratios'][name]}% | {BENCHMARK_RATIOS[name]}% |"
        )

    lines += ["", "## 二级指标", "", "| 小类 | 大类 | 频次 | 占比 |", "|---|---|---:|---:|"]
    for name in SUBCATEGORY_ORDER:
        lines.append(
            f"| {name} | {SUBCATEGORIES[name]} | "
            f"{summary['subcategory_counts'][name]} | "
            f"{summary['subcategory_ratios'][name]}% |"
        )

    lines += ["", "## 分类明细（前 30 条）", "", "| 时间 | 角色 | 内容 | 分类 |", "|---|---|---|---|"]
    for item in results[:30]:
        content = item["content"].replace("|", "｜")
        lines.append(
            f"| {item['time']} | {item['role']} | {content} | {item['subcategory']} |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_charts(summary: dict, path: Path) -> None:
    """生成一级指标对比 + 二级指标频次图。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Windows 中文字体；找不到时退回默认字体，至少不报错
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # 左图：一级指标当前 vs 优质课堂
    x = range(len(CATEGORY_ORDER))
    current = [summary["category_ratios"][name] for name in CATEGORY_ORDER]
    benchmark = [BENCHMARK_RATIOS[name] for name in CATEGORY_ORDER]
    width = 0.36
    ax1.bar([i - width / 2 for i in x], current, width, label="当前课堂", color="#4C78A8")
    ax1.bar([i + width / 2 for i in x], benchmark, width, label="优质课堂", color="#F58518")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(CATEGORY_ORDER)
    ax1.set_ylabel("占比（%）")
    ax1.set_title("一级指标对比")
    ax1.legend()
    ax1.set_ylim(0, max(100, max(current + benchmark) + 10))
    for i, value in enumerate(current):
        ax1.text(i - width / 2, value + 1, f"{value:.1f}%", ha="center", fontsize=9)
    for i, value in enumerate(benchmark):
        ax1.text(i + width / 2, value + 1, f"{value}%", ha="center", fontsize=9)

    # 右图：二级指标频次（横向条形图）
    names = SUBCATEGORY_ORDER
    counts = [summary["subcategory_counts"][name] for name in names]
    y = list(range(len(names)))
    ax2.barh(y, counts, color="#54A24B")
    ax2.set_yticks(y)
    ax2.set_yticklabels(names)
    ax2.invert_yaxis()
    ax2.set_xlabel("出现频次")
    ax2.set_title("二级指标频次")
    for i, value in enumerate(counts):
        ax2.text(value + 0.1, i, str(value), va="center", fontsize=9)
    ax2.set_xlim(0, max(counts + [1]) + 2)

    fig.suptitle("课堂话语形式分类统计", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="课堂话语形式分类、清洗与频次统计"
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="对话 CSV")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="输出目录")
    parser.add_argument("--prompt", default=str(DEFAULT_PROMPT), help="分类提示词")
    parser.add_argument(
        "--model",
        default=os.getenv("QWEN_DISCOURSE_MODEL", "qwen3.8-flash"),
        help="模型名；可用 qwen3.8-flash / qwen3.8-max",
    )
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 句，便于试跑")
    parser.add_argument("--timeout", type=int, default=120, help="单句请求超时")
    parser.add_argument("--sleep", type=float, default=0.2, help="每句之间的间隔秒数")
    args = parser.parse_args(argv)

    started_at = time.time()
    try:
        settings = Settings.load()
        settings.require_dashscope()
        system_prompt = load_prompt(Path(args.prompt).expanduser())
        sentences = load_sentences(Path(args.input).expanduser(), args.limit)
        if not sentences:
            raise DiscourseError("没有读取到有效句子")

        load_cache()
        output_dir = Path(args.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"输入：{Path(args.input).expanduser().resolve()}")
        print(f"句子数：{len(sentences)}")
        print(f"模型：{args.model}")
        print("开始分类…\n")

        results = []
        failed_count = 0
        for i, sentence in enumerate(sentences, 1):
            try:
                raw, sub, category = classify_sentence(
                    role=sentence["role"],
                    content=sentence["content"],
                    system_prompt=system_prompt,
                    api_key=settings.dashscope_api_key,
                    base_url=settings.dashscope_base_url,
                    model=args.model,
                    timeout=args.timeout,
                )
            except DiscourseError as exc:
                print(f"处理句子 {i}/{len(sentences)} 失败：{exc}")
                raw, sub, category = "", "未分类", "未分类"
                failed_count += 1

            print(f"处理句子 {i}/{len(sentences)}: {sentence['role']}：{sentence['content']}...")
            print(f"原始分类： {raw}")
            print(f"清洗后分类： {sub!r}\n")

            results.append(
                {
                    **sentence,
                    "raw": raw,
                    "subcategory": sub,
                    "category": category,
                }
            )

            # 每 5 句保存一次缓存，防止中途中断
            if i % 5 == 0:
                save_cache()
            if args.sleep:
                time.sleep(args.sleep)

        save_cache()

        summary = summarize(results)
        csv_path = output_dir / "discourse_result.csv"
        json_path = output_dir / "discourse_summary.json"
        md_path = output_dir / "discourse_report.md"
        png_path = output_dir / "discourse_distribution.png"

        write_csv(results, csv_path)
        write_report(summary, results, md_path, args.model)
        payload = {
            "model": args.model,
            "input": str(Path(args.input).expanduser().resolve()),
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "elapsed_seconds": round(time.time() - started_at, 1),
            "regex_filtered": 0,
            "sent_to_model": len(sentences),
            "call_failed": failed_count,
            **summary,
            "results": results,
        }
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        plot_charts(summary, png_path)

        print("分类完成：")
        print(f"  有效分类：{summary['valid']} / {summary['total']}")
        print(f"  跳过：{summary['skipped']}，未分类：{summary['unclassified']}")
        print("  一级指标占比：")
        for name in CATEGORY_ORDER:
            print(
                f"    {name}: {summary['category_counts'][name]} 次，"
                f"{summary['category_ratios'][name]}%"
            )
        print(f"  CSV：{csv_path}")
        print(f"  JSON：{json_path}")
        print(f"  报告：{md_path}")
        print(f"  图表：{png_path}")
        return 0

    except (OSError, ValueError, DiscourseError, json.JSONDecodeError, csv.Error) as exc:
        print(f"分析失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
