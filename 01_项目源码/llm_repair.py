# -*- coding: utf-8 -*-
"""调用阿里云百炼模型，修复课堂对话文本并重新分配角色。

输入：
    output/test_dialogue_role.json   # 带原始 spk（段落-1/2/3）的对话 JSON
输出：
    output/test_dialogue_repaired.json

流程：
    1. 读取对话 JSON，只把 index/start_time/end_time/role/content 发给模型；
    2. 系统提示词从 prompts/dialogue_repair_prompt.md 读取，可人工修改；
    3. 模型返回同数量的 JSON 数组，修复 content、role；
    4. 用 index 对齐回原始对话，保留原始时间、段落索引等字段；
    5. 保存修复结果和变更记录，方便人工复核。

为什么用 index 对齐：
    模型有时会漏项、多项或改动顺序。以 index 为准可以保证时间字段
    不被模型改坏；缺失的条目保留原文，并记录 warning。

运行：
    python llm_repair.py
    python llm_repair.py --input output/test_dialogue_role.json \
        --output output/test_dialogue_repaired.json
    python llm_repair.py --model qwen3.8-flash --temperature 0.1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Optional

import requests

from config import Settings

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_PROMPT = PROJECT_DIR / "prompts" / "dialogue_repair_prompt.md"
DEFAULT_INPUT = PROJECT_DIR / "output" / "test_dialogue_role.json"
DEFAULT_OUTPUT = PROJECT_DIR / "output" / "test_dialogue_repaired.json"

# 只允许模型输出这三种角色
VALID_ROLES = {"老师", "学生", "未知"}


class RepairError(Exception):
    """对话修复过程中的异常。"""


def load_prompt(path: Path) -> str:
    """读取提示词文件，只取正文部分。

    文件开头有标题和说明（Markdown），真正给模型的提示词从
    “你是课堂录音...”开始。这样既方便人阅读，也不会把标题发给模型。
    """
    if not path.is_file():
        raise FileNotFoundError(f"提示词文件不存在：{path}")
    text = path.read_text(encoding="utf-8").strip()
    marker = "你是课堂录音"
    index = text.find(marker)
    if index >= 0:
        text = text[index:]
    if not text:
        raise ValueError(f"提示词文件为空：{path}")
    return text


def load_dataset(path: Path, level: Optional[str] = None) -> tuple:
    """读取对话或段落 JSON。

    参数：
        path: 输入 JSON。
        level: 指定 "dialogues" 或 "paragraphs"；不指定时优先 dialogues。

    返回：
        (data, key)，key 为 "dialogues" 或 "paragraphs"。
    """
    if not path.is_file():
        raise FileNotFoundError(f"输入 JSON 不存在：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("输入 JSON 顶层必须是对象")

    if level:
        if not isinstance(data.get(level), list):
            raise ValueError(f"输入 JSON 缺少 {level} 列表")
        return data, level

    for key in ("dialogues", "paragraphs"):
        if isinstance(data.get(key), list):
            return data, key
    raise ValueError("输入 JSON 缺少 dialogues 或 paragraphs 列表")


def build_model_input(dialogues: list) -> list:
    """只保留模型需要的字段，避免把 words/paragraphs 等大字段发过去。

    start_time/end_time 原样传给模型，但在代码里最终仍以原始值为准，
    模型即使改了也不会影响输出。
    """
    items = []
    for dialogue in dialogues:
        items.append(
            {
                "index": dialogue.get("index"),
                "start_time": dialogue.get("start_time"),
                "end_time": dialogue.get("end_time"),
                "role": dialogue.get("role"),
                "content": dialogue.get("content"),
            }
        )
    return items


def _chat_completion(
    *,
    api_key: str,
    base_url: str,
    model: str,
    system_prompt: str,
    dialogues: list,
    temperature: float,
    max_tokens: int,
    timeout: int,
) -> tuple:
    """调用阿里云 OpenAI 兼容接口，返回 (content, usage)。"""
    items = build_model_input(dialogues)
    user_prompt = (
        "请修复下面这段课堂对话的 ASR 噪声，并重新标注角色。\n"
        "输入 JSON 数组如下：\n"
        + json.dumps(items, ensure_ascii=False, indent=2)
    )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    endpoint = base_url.rstrip("/") + "/chat/completions"

    last_error = None
    for attempt in range(3):
        try:
            response = requests.post(
                endpoint,
                headers=headers,
                json=payload,
                timeout=timeout,
            )
        except requests.RequestException as exc:
            last_error = RepairError(f"请求阿里云模型失败：{exc}")
            if attempt < 2:
                time.sleep(2 ** attempt)
                continue
            raise last_error

        if response.status_code == 200:
            data = response.json()
            choices = data.get("choices") or []
            if not choices:
                raise RepairError(f"模型没有返回 choices：{data}")
            message = choices[0].get("message") or {}
            content = message.get("content")
            if not content:
                raise RepairError("模型返回内容为空")
            return str(content), data.get("usage") or {}

        # 429/5xx 退避重试
        if response.status_code in (429, 500, 502, 503, 504) and attempt < 2:
            last_error = RepairError(
                f"模型暂时失败（HTTP {response.status_code}）：{response.text[:300]}"
            )
            time.sleep(2 ** attempt)
            continue

        if response.status_code == 401:
            raise RepairError("阿里云鉴权失败：请检查 DASHSCOPE_API_KEY")
        raise RepairError(
            f"模型调用失败（HTTP {response.status_code}）：{response.text[:500]}"
        )

    raise last_error or RepairError("模型调用失败")


def parse_repair_output(text: str) -> list:
    """解析模型返回的 JSON，兼容三种常见形式：

    1. 纯 JSON 数组：[...]
    2. Markdown 代码块：```json [...] ```
    3. 对象包装：{"dialogues":[...]}

    模型偶尔会在 JSON 前后加解释，这里用 raw_decode 从第一个
    [ 或 { 开始解析，忽略后面的文字。
    """
    text = text.strip()
    if not text:
        raise RepairError("模型返回为空")

    # 去掉 ```json / ``` 代码块围栏
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2:
            lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            text = "\n".join(lines).strip()

    starts = [pos for pos in (text.find("["), text.find("{")) if pos >= 0]
    if not starts:
        raise RepairError(f"模型返回不是 JSON：{text[:300]}")
    start = min(starts)

    try:
        data, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as exc:
        raise RepairError(f"模型返回 JSON 解析失败：{exc}\n原文前 500 字：{text[:500]}") from exc

    if isinstance(data, dict):
        for key in ("dialogues", "data", "results"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            raise RepairError(f"模型返回对象中没有 dialogues：{data}")
    if not isinstance(data, list):
        raise RepairError(f"模型返回不是数组：{type(data).__name__}")
    return data


def normalize_role(value, fallback: str) -> str:
    """把模型返回的角色规范化为老师/学生/未知。"""
    raw = str(value or "").strip()
    mapping = {
        "老师": "老师",
        "教师": "老师",
        "teacher": "老师",
        "学生": "学生",
        "student": "学生",
        "未知": "未知",
        "unknown": "未知",
        "": "未知",
    }
    normalized = mapping.get(raw)
    if normalized:
        return normalized
    # 模型偶尔会返回“段落-1”之类的原始标签，原样保留没有意义，
    # 这里退回原始对话的角色，避免把数据改坏。
    return fallback


def apply_repairs(original: dict, repaired_items: list, key: str = "dialogues") -> tuple:
    """把模型结果按 index 合并回原始对话/段落。

    参数：
        original: 原始 JSON 对象。
        repaired_items: 模型返回的数组。
        key: "dialogues" 或 "paragraphs"。

    返回：
        (new_items, changes, warnings)
    """
    original_items = original[key]
    by_index = {}
    warnings = []

    for item in repaired_items:
        if not isinstance(item, dict):
            continue
        try:
            index = int(item.get("index"))
        except (TypeError, ValueError):
            continue
        by_index[index] = item

    new_items = []
    changes = []
    for dialogue in original_items:
        index = int(dialogue.get("index"))
        item = by_index.get(index)
        if item is None:
            warnings.append(f"模型漏掉 index={index}，保留原文")
            new_items.append(dict(dialogue))
            continue

        before_role = str(dialogue.get("role") or "")
        before_content = str(dialogue.get("content") or "")
        after_role = normalize_role(item.get("role"), before_role)
        after_content = str(item.get("content") or "").strip()

        # 模型返回空内容时：如果原文有内容，保留原文并记录 warning，
        # 避免把有效内容误删；纯噪声条目可以保留空字符串。
        if not after_content and before_content:
            warnings.append(f"index={index} 模型返回空内容，保留原文")
            after_content = before_content

        repaired = dict(dialogue)
        repaired["raw_role"] = before_role
        repaired["role"] = after_role
        repaired["spk"] = after_role
        repaired["content"] = after_content
        repaired["char_count"] = len(after_content)
        repaired["is_noise"] = not bool(after_content)
        new_items.append(repaired)

        if after_role != before_role or after_content != before_content:
            changes.append(
                {
                    "index": index,
                    "before": {"role": before_role, "content": before_content},
                    "after": {"role": after_role, "content": after_content},
                }
            )

    # 模型多返回的 index 不写入结果，只记录 warning
    original_indexes = {int(d.get("index")) for d in original_items}
    extra = sorted(set(by_index) - original_indexes)
    if extra:
        warnings.append(f"模型多返回 index={extra}，已忽略")

    return new_items, changes, warnings


def save_result(
    *,
    source: Path,
    model: str,
    repaired: list,
    changes: list,
    warnings: list,
    usage: dict,
    output: Path,
    key: str = "dialogues",
) -> dict:
    """保存修复结果，并返回写入的 payload。

    key="dialogues" 时输出 dialogues；key="paragraphs" 时输出 paragraphs。
    同时保留 item_count 和 level，方便下游脚本判断粒度。
    """
    role_counts = Counter(d.get("role", "未知") for d in repaired)
    payload = {
        "source": str(source),
        "model": model,
        "level": key,
        "repaired_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "item_count": len(repaired),
        "dialogue_count": len(repaired),
        "role_counts": dict(role_counts),
        "change_count": len(changes),
        "warnings": warnings,
        "usage": usage,
        "changes": changes,
        key: repaired,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="调用阿里云 Qwen 模型修复课堂对话文本和角色"
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="对话 JSON 或段落 JSON",
    )
    parser.add_argument(
        "--level",
        choices=("dialogues", "paragraphs"),
        default=None,
        help="输入粒度；不指定时优先 dialogues，段落文件可显式传 paragraphs",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="修复后的 JSON 路径；默认 dialogues->test_dialogue_repaired.json，paragraphs->test_paragraphs_repaired.json",
    )
    parser.add_argument(
        "--prompt",
        default=str(DEFAULT_PROMPT),
        help="系统提示词 Markdown 文件",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("QWEN_REPAIR_MODEL", "qwen3.8-flash"),
        help="阿里云模型名；当前可用 qwen3.8-flash / qwen3.8-max",
    )
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印输入条数和提示词长度，不调用模型",
    )
    args = parser.parse_args(argv)

    try:
        source = Path(args.input).expanduser().resolve()
        dataset, key = load_dataset(source, args.level)
        system_prompt = load_prompt(Path(args.prompt).expanduser())
        items = dataset[key]

        if args.dry_run:
            print(f"输入：{source}")
            print(f"粒度：{key}")
            print(f"条数：{len(items)}")
            print(f"提示词长度：{len(system_prompt)} 字")
            print(f"模型：{args.model}")
            print("dry-run：不调用模型")
            return 0

        settings = Settings.load()
        settings.require_dashscope()

        print(f"输入：{source}")
        print(f"粒度：{key}")
        print(f"条数：{len(items)}")
        print(f"模型：{args.model}")
        print("正在调用模型修复…", flush=True)

        content, usage = _chat_completion(
            api_key=settings.dashscope_api_key,
            base_url=settings.dashscope_base_url,
            model=args.model,
            system_prompt=system_prompt,
            dialogues=items,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
        )
        repaired_items = parse_repair_output(content)
        repaired, changes, warnings = apply_repairs(dataset, repaired_items, key)

        if args.output:
            output = Path(args.output).expanduser().resolve()
        elif key == "paragraphs":
            output = PROJECT_DIR / "output" / "test_paragraphs_repaired.json"
        else:
            output = DEFAULT_OUTPUT

        payload = save_result(
            source=source,
            model=args.model,
            repaired=repaired,
            changes=changes,
            warnings=warnings,
            usage=usage,
            output=output,
            key=key,
        )

        print("\n修复完成：")
        print(f"  文件：{output}")
        print(f"  条数：{payload['item_count']}")
        print(f"  角色统计：{payload['role_counts']}")
        print(f"  修改条数：{payload['change_count']}")
        if warnings:
            print(f"  警告：{len(warnings)} 条（已写入 JSON）")

        print("\n前 5 条预览：")
        for item in repaired[:5]:
            preview = item["content"][:100] + ("…" if len(item["content"]) > 100 else "")
            print(
                f"  [{item['start_time']} - {item['end_time']}] "
                f"{item['role']}：{preview}"
            )
        return 0

    except (OSError, ValueError, RepairError, json.JSONDecodeError) as exc:
        print(f"修复失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
