# -*- coding: utf-8 -*-
"""把话语分析结果保存成老师要求的 3 个文件，并生成数据解读。

输入：
    output/analysis/discourse_summary.json

输出（默认 output/final/）：
    discourse_dialogue_classification.txt   对话 + 分类
    discourse_metrics.csv                   指标表（维度/一级/二级/频次/总计/占比/汇总/优质课）
    discourse_metrics.json                  指标 JSON（含 data interpretation）
    discourse_interpretation.txt            单独的数据解读，方便截图

运行：
    python build_discourse_report.py
    python build_discourse_report.py --with-time
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Optional

import requests

from config import Settings

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_DIR / "output" / "analysis" / "discourse_summary.json"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output" / "final"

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

# 一级指标优质课堂基准（与 discourse_analyzer.py 一致）
BENCHMARK = {
    "知识理解": 76,
    "表达交流": 12,
    "实践应用": 0,
    "创造迁移": 12,
}

# 二级指标优质课堂参考值。
# 知识理解的 2/20/54 来自老师 JSON 截图；
# 其他大类按对应一级基准拆分，可在本文件顶部按需调整。
BENCHMARK_SUB = {
    "观察记忆": 2,
    "概括理解": 20,
    "说明论证": 54,
    "经历经验": 4,
    "主观看法": 4,
    "情感态度": 4,
    "分析计算": 0,
    "推测解释": 0,
    "简单问题解决": 0,
    "综合问题解决": 0,
    "猜想探究": 0,
    "发现创新": 12,
}


class ReportError(Exception):
    """生成报告时的异常。"""


def load_analysis(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"找不到分析结果：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError("分析 JSON 缺少 results 列表")
    return data


def build_counts(data: dict) -> tuple:
    """从逐句结果重新统计，保证和明细一致。"""
    results = data["results"]
    valid = [
        item
        for item in results
        if item.get("subcategory") not in ("跳过", "未分类")
    ]
    total_valid = len(valid)

    category_counts = {name: 0 for name in CATEGORY_ORDER}
    sub_counts = {name: 0 for name in SUBCATEGORY_ORDER}
    for item in valid:
        cat = item.get("category")
        sub = item.get("subcategory")
        if cat in category_counts:
            category_counts[cat] += 1
        if sub in sub_counts:
            sub_counts[sub] += 1

    category_ratios = {
        name: round(category_counts[name] / total_valid * 100, 1) if total_valid else 0.0
        for name in CATEGORY_ORDER
    }
    sub_ratios = {
        name: round(sub_counts[name] / total_valid * 100, 1) if total_valid else 0.0
        for name in SUBCATEGORY_ORDER
    }
    return valid, category_counts, category_ratios, sub_counts, sub_ratios


def write_txt(valid: list, path: Path, with_time: bool = False) -> None:
    """写“对话 + 分类”的 TXT。"""
    lines = []
    for item in valid:
        role = str(item.get("role") or "未知").strip()
        content = str(item.get("content") or "").strip()
        category = str(item.get("category") or "未分类").strip()
        subcategory = str(item.get("subcategory") or "未分类").strip()
        prefix = ""
        if with_time:
            prefix = f"[{item.get('time', '00:00')}] "
        lines.append(f"{prefix}{role}：{content} | {category} | {subcategory}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(
    category_counts: dict,
    category_ratios: dict,
    sub_counts: dict,
    sub_ratios: dict,
    total_valid: int,
    path: Path,
) -> None:
    """写老师截图格式的指标 CSV。"""
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["维度", "一级指标", "二级指标", "频次(次)", "总计(次)", "占比", "汇总", "优质课"]
        )
        for category in CATEGORY_ORDER:
            for index, subcategory in enumerate(
                [name for name in SUBCATEGORY_ORDER if SUBCATEGORY_TO_CATEGORY[name] == category]
            ):
                first = index == 0
                writer.writerow(
                    [
                        "师生话语功能" if first else "",
                        category if first else "",
                        subcategory,
                        sub_counts[subcategory],
                        total_valid,
                        f"{sub_ratios[subcategory]:.1f}%",
                        f"{category_ratios[category]:.1f}%" if first else "",
                        f"{BENCHMARK[category]}%" if first else "",
                    ]
                )


def build_json(
    summary_text: str,
    category_counts: dict,
    category_ratios: dict,
    sub_counts: dict,
    sub_ratios: dict,
    total_valid: int,
    total: int,
    model: str,
) -> dict:
    """按老师截图的结构生成 JSON。"""
    classifications = []
    for category in CATEGORY_ORDER:
        subs = []
        for subcategory in [
            name for name in SUBCATEGORY_ORDER if SUBCATEGORY_TO_CATEGORY[name] == category
        ]:
            subs.append(
                {
                    "secondary_category_name": subcategory,
                    "ratio": sub_ratios[subcategory],
                    "Quality_lessons": BENCHMARK_SUB[subcategory],
                }
            )
        classifications.append(
            {
                "primary_category_name": category,
                "ratio": category_ratios[category],
                "Quality_lessons": BENCHMARK[category],
                "secondary_classifications": subs,
            }
        )

    return {
        "discourse_form": {
            "summary": summary_text,
            "total": total,
            "valid": total_valid,
            "model": model,
            "classifications": classifications,
        }
    }


def build_interpretation_prompt(data: dict, category_ratios: dict, sub_ratios: dict) -> str:
    """构造“数据解读”提示词，按老师给的 200-300 字要求。"""
    total = data.get("total", 0)
    valid = data.get("valid", 0)
    sub_lines = "\n".join(
        f"  {name}: {sub_ratios[name]:.1f}% (优质课: {BENCHMARK_SUB[name]}%)"
        for name in SUBCATEGORY_ORDER
    )
    return f"""
你是一位教育专家，需要根据课堂对话分类数据撰写一份专业分析报告。
报告要求：
1. 对比实际分布与优质课堂指标，分析教学亮点
2. 指出需要改进的方面
3. 提供具体教学建议
4. 语言专业、简洁，字数在200-300字
5. 只输出一段分析文字，不要标题、列表、Markdown 或额外解释

班级课堂对话分类统计数据：
总句子数: {total}
有效分类句子: {valid} ({valid / total * 100 if total else 0:.1f}%)

大类分布:
  知识理解: {category_ratios['知识理解']:.1f}% (优质课堂指标: {BENCHMARK['知识理解']}%)
  表达交流: {category_ratios['表达交流']:.1f}% (优质课堂指标: {BENCHMARK['表达交流']}%)
  实践应用: {category_ratios['实践应用']:.1f}% (优质课堂指标: {BENCHMARK['实践应用']}%)
  创造迁移: {category_ratios['创造迁移']:.1f}% (优质课堂指标: {BENCHMARK['创造迁移']}%)

小类分布:
{sub_lines}
""".strip()


def call_qwen(
    *,
    api_key: str,
    base_url: str,
    model: str,
    prompt: str,
    timeout: int = 180,
) -> str:
    """调用 Qwen 生成数据解读。"""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "你是一位专业、客观的课堂教学分析专家。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.4,
        "max_tokens": 700,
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
                # 本机代理未启动时 requests 会读取 HTTP(S)_PROXY 并报 ProxyError，
                # 这里显式绕过代理，直连阿里云。
                proxies={"http": None, "https": None},
            )
        except requests.RequestException as exc:
            last_error = exc
            if attempt < 2:
                continue
            raise ReportError(f"数据解读请求失败：{exc}") from exc

        if response.status_code == 200:
            choices = response.json().get("choices") or []
            if choices:
                content = (choices[0].get("message") or {}).get("content")
                if content:
                    return str(content).strip()
            raise ReportError("数据解读返回为空")
        if response.status_code in (429, 500, 502, 503, 504) and attempt < 2:
            last_error = ReportError(f"HTTP {response.status_code}")
            continue
        raise ReportError(
            f"数据解读失败（HTTP {response.status_code}）：{response.text[:300]}"
        )
    raise ReportError(f"数据解读失败：{last_error}")


def fallback_summary(category_ratios: dict) -> str:
    """模型不可用时的兜底解读，保证 3 个文件仍能生成。"""
    high = max(category_ratios, key=category_ratios.get)
    low = min(category_ratios, key=category_ratios.get)
    return (
        f"本节课话语功能以“{high}”为主，占比 {category_ratios[high]:.1f}%，"
        f"说明课堂重视相关能力的培养；但“{low}”占比仅 {category_ratios[low]:.1f}%，"
        "与优质课堂参考值仍有差距。建议在后续教学中增加开放性问题、学生表达和迁移应用环节，"
        "让学生在真实情境中综合运用知识，促进课堂话语结构更加均衡。"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="生成对话分类 TXT、指标 CSV、指标 JSON 和数据解读"
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="discourse_summary.json")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="输出目录")
    parser.add_argument("--model", default=os.getenv("QWEN_REPORT_MODEL", "qwen3.8-flash"))
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--with-time", action="store_true", help="TXT 中同时保存对话时间")
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="不调用模型，用规则模板生成数据解读",
    )
    args = parser.parse_args(argv)

    try:
        data = load_analysis(Path(args.input).expanduser().resolve())
        valid, category_counts, category_ratios, sub_counts, sub_ratios = build_counts(data)
        total = int(data.get("total", len(data["results"])))

        output_dir = Path(args.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        if args.no_llm:
            summary = fallback_summary(category_ratios)
        else:
            settings = Settings.load()
            settings.require_dashscope()
            prompt = build_interpretation_prompt(data, category_ratios, sub_ratios)
            summary = call_qwen(
                api_key=settings.dashscope_api_key,
                base_url=settings.dashscope_base_url,
                model=args.model,
                prompt=prompt,
                timeout=args.timeout,
            )

        if len(summary) < 80:
            summary = fallback_summary(category_ratios)

        txt_path = output_dir / "discourse_dialogue_classification.txt"
        csv_path = output_dir / "discourse_metrics.csv"
        json_path = output_dir / "discourse_metrics.json"
        summary_path = output_dir / "discourse_interpretation.txt"

        write_txt(valid, txt_path, with_time=args.with_time)
        write_csv(category_counts, category_ratios, sub_counts, sub_ratios, len(valid), csv_path)

        payload = build_json(
            summary,
            category_counts,
            category_ratios,
            sub_counts,
            sub_ratios,
            len(valid),
            total,
            args.model,
        )
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        summary_path.write_text(summary + "\n", encoding="utf-8")

        print("已生成：")
        print(f"  TXT：{txt_path}")
        print(f"  CSV：{csv_path}")
        print(f"  JSON：{json_path}")
        print(f"  数据解读：{summary_path}")
        print("\n数据解读：\n")
        print(summary)
        return 0

    except (OSError, ValueError, ReportError, json.JSONDecodeError, csv.Error) as exc:
        print(f"生成失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
