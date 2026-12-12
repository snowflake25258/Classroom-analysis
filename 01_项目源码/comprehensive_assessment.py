# -*- coding: utf-8 -*-
"""课堂综合评价：计算行为/情绪得分，并调用 Qwen 生成综合评语。

对应老师截图里的 comprehensive_assessment.py：
- 读取师生行为.csv、师生情绪.csv；
- 读取 local_weight_vectors.json 的权重；
- 用加权欧氏距离计算各维度得分；
- 综合得分 = 三个维度得分的平均值；
- 根据输出示例反推提示词，让模型写“总体评价 + 亮点 + 问题与建议”。

运行：
    python comprehensive_assessment.py
    python comprehensive_assessment.py --teaching-score 51.94
    python comprehensive_assessment.py --no-llm
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import requests

from config import Settings

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_BEHAVIOR = PROJECT_DIR / "data" / "师生行为.csv"
DEFAULT_EMOTION = PROJECT_DIR / "data" / "师生情绪.csv"
DEFAULT_WEIGHTS = PROJECT_DIR / "data" / "local_weight_vectors.json"
DEFAULT_OUTPUT = PROJECT_DIR / "output" / "final" / "comprehensive_assessment"

# 教学话语的 9 项权重在 local_weight_vectors.json 里；
# 但当前项目没有老师那份 9 类“师生话语.csv”，所以默认使用老师截图里的
# 教学话语得分。拿到自己的 9 类指标后，用 --teaching-score 传入即可。
DEFAULT_TEACHING_SCORE = 51.94


class AssessmentError(Exception):
    """综合评价生成异常。"""


def parse_percent(value) -> float:
    """把 "53%" / "53" 转成 53.0。"""
    text = str(value or "").strip().replace("%", "")
    try:
        return float(text)
    except ValueError:
        return 0.0


def read_indicator_csv(path: Path) -> tuple:
    """读取行为/情绪 CSV，返回 (指标列表, 实际向量, 优质课向量)。

    指标行特征：二级指标非空，占比非空。
    """
    if not path.is_file():
        raise FileNotFoundError(f"找不到指标文件：{path}")
    text = path.read_text(encoding="utf-8-sig")
    rows = list(csv.DictReader(text.splitlines()))
    indicators = []
    actual = []
    quality = []
    for row in rows:
        sub = (row.get("二级指标") or "").strip()
        ratio = (row.get("占比") or "").strip()
        if not sub or not ratio:
            continue
        indicators.append(
            {
                "primary": (row.get("一级指标") or "").strip(),
                "secondary": sub,
                "actual": parse_percent(ratio),
                "quality": parse_percent(row.get("优质课")),
            }
        )
        actual.append(parse_percent(ratio))
        quality.append(parse_percent(row.get("优质课")))
    if not actual:
        raise AssessmentError(f"没有从 {path} 读到指标行")
    return indicators, actual, quality


def weighted_score(actual: list, quality: list, weights: list) -> tuple:
    """按老师公式计算：

        Dw = sqrt(sum(Wi * (ei - ti)^2))
        Dmax = sqrt(sum(Wi * ei^2))
        S = 100 * (1 - Dw / Dmax)

    ei=优质课向量，ti=待测课向量。
    """
    if not (len(actual) == len(quality) == len(weights)):
        raise ValueError(
            f"向量长度不一致：actual={len(actual)}, quality={len(quality)}, weights={len(weights)}"
        )
    weighted_sum = 0.0
    for i in range(len(actual)):
        diff = quality[i] - actual[i]
        weighted_sum += weights[i] * diff * diff
    dw = math.sqrt(weighted_sum)

    max_sum = 0.0
    for i in range(len(quality)):
        max_sum += weights[i] * quality[i] * quality[i]
    dmax = math.sqrt(max_sum)

    score = 100.0 if dmax == 0 else 100.0 * (1 - dw / dmax)
    score = max(0.0, min(100.0, score))
    return round(score, 2), round(dw, 2), round(dmax, 2)


def load_weights(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    weights = data.get("local_weight_vectors") or {}
    if not weights:
        raise ValueError("权重 JSON 缺少 local_weight_vectors")
    return weights


def build_prompt(scores: dict, behavior: list, emotion: list, teaching_note: str) -> str:
    """根据输出示例反推的综合评价提示词。"""
    behavior_lines = "\n".join(
        f"  {x['primary']}-{x['secondary']}: 实际 {x['actual']:.0f}%，优质课 {x['quality']:.0f}%"
        for x in behavior
    )
    emotion_lines = "\n".join(
        f"  {x['primary']}-{x['secondary']}: 实际 {x['actual']:.0f}%，优质课 {x['quality']:.0f}%"
        for x in emotion
    )
    return f"""
你是一位课堂教学评价专家。请根据下面的量化得分和指标，写一段专业、客观的课堂综合评价。

【得分】
- 师生行为得分：{scores['behavior']:.2f}
- 教学话语得分：{scores['teaching']:.2f}
- 师生情绪得分：{scores['emotion']:.2f}
- 综合课堂得分：{scores['composite']:.2f}

【师生行为指标】
{behavior_lines}

【师生情绪指标】
{emotion_lines}

【教学话语说明】
{teaching_note}

【写作要求】
必须写成三段，不要标题、不要分点符号、不要 Markdown，总字数 450-650 字。
第一段：总体评价。给出综合评分（四舍五入到整数），概括行为、教学话语、情感三个维度的高低，指出哪个维度最突出、哪个维度需要改进。
第二段：具体亮点。结合行为/情绪指标中的真实数据，分析教师教学方式、师生互动、学生参与、情绪氛围等方面的优势；引用具体百分比或分数，不要空泛。
第三段：问题诊断与改进建议。对照优质课标准，指出教学话语或学生高阶思维方面的不足，给出 2-3 条可操作建议；语气专业、建设性，不要贬低教师。

【输出示例风格】
基于教学评估数据分析，本节课整体表现较为扎实……综合评分 73 分。从各维度来看，行为维度（90 分）表现最为突出……教学话语维度（52 分）有较大改进空间……情感维度（77 分）表现良好……
具体地，该节课中教师通过……（结合数据写亮点）。
但对照优质课标准，……（写不足与建议）。

只输出这三段正文，不要输出“以下是”等前缀。
""".strip()


def call_qwen(
    *,
    api_key: str,
    base_url: str,
    model: str,
    prompt: str,
    timeout: int = 180,
) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "你是一位专业、客观的课堂教学评价专家。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.5,
        "max_tokens": 1400,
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
                proxies={"http": None, "https": None},
            )
        except requests.RequestException as exc:
            last_error = exc
            if attempt < 2:
                continue
            raise AssessmentError(f"综合评价请求失败：{exc}") from exc

        if response.status_code == 200:
            choices = response.json().get("choices") or []
            if choices:
                content = (choices[0].get("message") or {}).get("content")
                if content:
                    return str(content).strip()
            raise AssessmentError("综合评价返回为空")
        if response.status_code in (429, 500, 502, 503, 504) and attempt < 2:
            last_error = AssessmentError(f"HTTP {response.status_code}")
            continue
        raise AssessmentError(
            f"综合评价失败（HTTP {response.status_code}）：{response.text[:300]}"
        )
    raise AssessmentError(f"综合评价失败：{last_error}")


def fallback_text(scores: dict) -> str:
    """模型不可用时的兜底评语。"""
    return (
        f"基于教学评估数据分析，本节课综合评分 {scores['composite']:.0f} 分。"
        f"从各维度看，师生行为得分 {scores['behavior']:.0f} 分，表现较为突出；"
        f"师生情绪得分 {scores['emotion']:.0f} 分，整体氛围良好；"
        f"教学话语得分 {scores['teaching']:.0f} 分，仍有提升空间。\n\n"
        "具体地，教师能够围绕课堂目标组织讲解、提问和练习，学生参与度较好，"
        "课堂情绪以积极、中性为主，师生互动整体顺畅，体现了较扎实的教学组织能力。\n\n"
        "但对照优质课标准，课堂话语中高阶思维和迁移创新类表达仍显不足。"
        "建议增加开放性问题和真实情境任务，预留学生表达与质疑的时间，"
        "并通过追问、比较、反思等方式，促进学生从知识接受走向深度建构。"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="课堂综合评价与 LLM 分析")
    parser.add_argument("--behavior-csv", default=str(DEFAULT_BEHAVIOR))
    parser.add_argument("--emotion-csv", default=str(DEFAULT_EMOTION))
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument(
        "--teaching-score",
        type=float,
        default=DEFAULT_TEACHING_SCORE,
        help="教学话语得分；当前没有 9 类话语 CSV，默认沿用老师截图值",
    )
    parser.add_argument("--model", default=os.getenv("QWEN_ASSESSMENT_MODEL", "qwen3.8-flash"))
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="输出前缀，生成 .txt/.json")
    args = parser.parse_args(argv)

    try:
        behavior, behavior_actual, behavior_quality = read_indicator_csv(
            Path(args.behavior_csv).expanduser()
        )
        emotion, emotion_actual, emotion_quality = read_indicator_csv(
            Path(args.emotion_csv).expanduser()
        )
        weights = load_weights(Path(args.weights).expanduser())

        behavior_score, behavior_dw, behavior_dmax = weighted_score(
            behavior_actual, behavior_quality, weights["师生行为"]
        )
        emotion_score, emotion_dw, emotion_dmax = weighted_score(
            emotion_actual, emotion_quality, weights["师生情绪"]
        )
        teaching_score = round(float(args.teaching_score), 2)
        composite = round((behavior_score + teaching_score + emotion_score) / 3, 2)

        scores = {
            "behavior": behavior_score,
            "teaching": teaching_score,
            "emotion": emotion_score,
            "composite": composite,
        }

        teaching_note = (
            "当前项目只有 12 类“话语功能”分类，没有老师那份 9 类“话语形式”CSV；"
            f"因此教学话语得分使用 {teaching_score:.2f}（老师截图示例值）。"
            "如需换成自己的数据，用 --teaching-score 传入你算出的分数。"
        )
        prompt = build_prompt(scores, behavior, emotion, teaching_note)

        if args.no_llm:
            assessment = fallback_text(scores)
        else:
            settings = Settings.load()
            settings.require_dashscope()
            assessment = call_qwen(
                api_key=settings.dashscope_api_key,
                base_url=settings.dashscope_base_url,
                model=args.model,
                prompt=prompt,
                timeout=args.timeout,
            )

        output = Path(args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        txt_path = output.with_suffix(".txt")
        json_path = output.with_suffix(".json")

        txt_path.write_text(assessment + "\n", encoding="utf-8")
        payload = {
            "scores": scores,
            "distance": {
                "behavior": {"dw": behavior_dw, "dmax": behavior_dmax},
                "emotion": {"dw": emotion_dw, "dmax": emotion_dmax},
            },
            "behavior_indicators": behavior,
            "emotion_indicators": emotion,
            "assessment": assessment,
            "model": args.model,
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print("综合得分：")
        print(f"  师生行为：{behavior_score:.2f}")
        print(f"  教学话语：{teaching_score:.2f}")
        print(f"  师生情绪：{emotion_score:.2f}")
        print(f"  综合课堂：{composite:.2f}")
        print(f"\nTXT：{txt_path}")
        print(f"JSON：{json_path}")
        print("\n综合评价：\n")
        print(assessment)
        return 0

    except (OSError, ValueError, AssessmentError, json.JSONDecodeError, csv.Error) as exc:
        print(f"生成失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
