# -*- coding: utf-8 -*-
"""课堂内容总结：调用阿里云 Qwen，对课堂对话文本生成课程内容总结。

对应老师截图里的 ClassNoteSummarizer：
    summarizer = ClassNoteSummarizer(api_key=...)
    response = summarizer.get_result(file_path)

与老师版本的差别：
1. 不依赖 openai SDK，直接用 requests 调 OpenAI 兼容接口；
2. 增加 CourseContext 参数，可控制输出中的教材版本、年级、学科、
   章节、课程名称、教学重点提示，避免模型把课程信息写错；
3. 输入支持 CSV（时间,角色,内容）、JSON（dialogues/paragraphs）和纯文本。

运行：
    python content_summary.py
    python content_summary.py --input output/test_dialogue.csv \
        --grade 八年级 --subject 数学 --course-name 概率统计 \
        --textbook 人教版 --chapter "第25章 概率初步"
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import requests

from config import Settings

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_DIR / "output" / "test_dialogue.csv"
DEFAULT_OUTPUT = PROJECT_DIR / "output" / "course_summary"

SYSTEM_PROMPT = "你是一个擅长总结和整理课堂笔记的学习助手。"


class SummaryError(Exception):
    """课堂总结生成过程中的异常。"""


@dataclass
class CourseContext:
    """用于控制总结文本中课程信息的参数。

    这些参数会直接写进提示词，模型必须使用它们，不能自行改成
    其他年级/学科/课程名称。
    """

    textbook: str = "人教版"
    subject: str = "数学"
    grade: str = "八年级"
    chapter: str = "第25章 概率初步"
    course_name: str = "概率统计"
    teaching_focus: str = "随机事件、概率的意义、用频率估计概率"

    def prompt_block(self) -> str:
        """生成提示词中的“课程信息”段落。"""
        chapter = self.chapter.strip() or "（未提供，请根据实录判断）"
        focus = self.teaching_focus.strip() or "请根据课堂实录提炼"
        return (
            "# 必须使用的课程信息（不得改写年级、学科、课程名称）\n"
            f"- 教材版本：{self.textbook}\n"
            f"- 学科：{self.subject}\n"
            f"- 年级：{self.grade}\n"
            f"- 章节：{chapter}\n"
            f"- 课程名称：{self.course_name}\n"
            f"- 教学重点提示：{focus}\n"
        )


def read_transcript(path: Path) -> str:
    """读取 CSV / JSON / 纯文本，拼成适合模型阅读的课堂实录。

    支持：
    - 三列 CSV：时间,角色,内容
    - 四列 CSV：角色,start_ms,end_ms,内容
    - JSON：dialogues 或 paragraphs
    - .txt：原样读取
    """
    if not path.is_file():
        raise FileNotFoundError(f"输入文件不存在：{path}")

    suffix = path.suffix.lower()

    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data.get("dialogues") or data.get("paragraphs") or []
        lines = []
        for row in rows:
            role = str(row.get("role") or row.get("spk") or "未知").strip()
            content = str(row.get("content") or row.get("paragraph_text") or "").strip()
            if content:
                lines.append(f"{role}：{content}")
        return "\n".join(lines)

    if suffix == ".csv":
        text = path.read_text(encoding="utf-8-sig")
        reader = csv.DictReader(text.splitlines())
        lines = []
        for row in reader:
            # 三列格式：时间,角色,内容
            role = row.get("角色") or row.get("role") or row.get("spk") or "未知"
            content = row.get("内容") or row.get("content") or ""
            if content.strip():
                lines.append(f"{str(role).strip()}：{content.strip()}")
        return "\n".join(lines)

    # .txt 或其他文本
    return path.read_text(encoding="utf-8-sig").strip()


def build_prompt(content: str, context: CourseContext) -> str:
    """构造课堂总结提示词。"""
    return f"""
# 任务
你的核心任务是仔细阅读并分析下方提供的课堂实录口水稿，将其精炼并整合为一段高度浓缩、逻辑连贯的课程内容总结。

{context.prompt_block()}
# 输出结构与要素
你生成的段落必须自然地包含以下四个核心要素：
1. 章节背景：明确课程来源，包括教材版本、学段年级、章节名称和课程名称。必须以此信息作为段落的开头，格式为：“本课内容为{context.textbook}{context.grade}{context.subject}{context.chapter}“{context.course_name}”……”。
2. 知识背景：阐述本节知识点在整个学科知识体系或学习阶段中的宏观定位、作用与承接关系，语言力求精炼、准确。
3. 教学目标：从学生的视角出发，凝练本节课旨在引导学生达成的主要学习目标，包括知识、技能与素养的提升。可参考表述：“通过本课学习，旨在引导学生发现……、认识……、理解……、并感悟……”。
4. 教学重点：基于以上背景和目标，精准识别并陈述本节课的核心教学重点。必须以此信息作为段落的结尾，格式为：“基于此，本节课的教学重点是：……”。若有多个重点，请使用分号（；）分隔。

# 关键要求
- 无缝整合：必须将上述四个要素无缝融合为一个逻辑通顺、行文流畅的独立段落。
- 结构要求：段落必须以“本课内容为……”起头，并以“基于此，本节课的教学重点是：……”收尾。
- 格式要求：必须输出完整一段内容，严禁使用任何形式的列表（如 1、2、3）、分点符号（•）或 JSON 格式。
- 信息要求：必须严格使用上方“课程信息”中的教材版本、年级、学科、章节、课程名称，不得自行改成其他课程。
- 内容要求：输出内容除了这段总结文字外，不应包含任何标题、解释、前言或任何其他额外标记。

# 下面是你需要查看并总结的口水稿内容：
{content}
""".strip()


class ClassNoteSummarizer:
    """课堂内容总结器，接口对齐老师截图。"""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: Optional[str] = None,
        model: str = "qwen3.8-flash",
        context: Optional[CourseContext] = None,
        timeout: int = 300,
        max_tokens: int = 1500,
        temperature: float = 0.3,
    ) -> None:
        if not api_key:
            raise ValueError("缺少 DashScope API Key")
        # 兼容老师写法：ClassNoteSummarizer(api_key=...)
        # 不传 base_url 时自动从 .env 读取。
        if not base_url:
            base_url = Settings.load().dashscope_base_url
        if not base_url:
            raise ValueError("缺少 DashScope base_url")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.context = context or CourseContext()
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.temperature = temperature

    def read_draft(self, file_path) -> str:
        """读取课堂实录文本（CSV/JSON/TXT），对应老师的 read_draft。"""
        return read_transcript(Path(file_path).expanduser().resolve())

    def summarize_notes(self, content: str) -> str:
        """调用模型生成课程内容总结。"""
        if not content.strip():
            raise SummaryError("课堂实录为空，无法生成总结")

        prompt = build_prompt(content, self.context)
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        endpoint = self.base_url + "/chat/completions"

        last_error = None
        for attempt in range(3):
            try:
                response = requests.post(
                    endpoint,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                last_error = SummaryError(f"请求模型失败：{exc}")
                if attempt < 2:
                    time.sleep(2 ** attempt)
                    continue
                raise last_error

            if response.status_code == 200:
                data = response.json()
                choices = data.get("choices") or []
                if not choices:
                    raise SummaryError(f"模型没有返回 choices：{data}")
                content_text = (choices[0].get("message") or {}).get("content")
                if not content_text:
                    raise SummaryError("模型返回内容为空")
                return str(content_text).strip()

            if response.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                last_error = SummaryError(
                    f"模型暂时失败（HTTP {response.status_code}）：{response.text[:300]}"
                )
                time.sleep(2 ** attempt)
                continue

            if response.status_code == 401:
                raise SummaryError("阿里云鉴权失败：请检查 DASHSCOPE_API_KEY")
            raise SummaryError(
                f"模型调用失败（HTTP {response.status_code}）：{response.text[:500]}"
            )

        raise last_error or SummaryError("模型调用失败")

    def get_result(self, file_path) -> dict:
        """读取实录并生成总结，返回老师截图里的 dict 结构。"""
        path = Path(file_path).expanduser().resolve()
        content = self.read_draft(path)
        summary = self.summarize_notes(content)
        return {
            "status": "success",
            "file_path": str(path),
            "content_summary": summary,
        }


def save_result(result: dict, output_prefix: Path, context: CourseContext, model: str) -> tuple:
    """保存 .txt 和 .json 两份结果，返回路径。"""
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    txt_path = output_prefix.with_suffix(".txt")
    json_path = output_prefix.with_suffix(".json")

    summary = result.get("content_summary", "")
    txt_path.write_text(summary + "\n", encoding="utf-8")

    payload = {
        **result,
        "model": model,
        "context": asdict(context),
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return txt_path, json_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="调用阿里云 Qwen 生成课堂内容总结"
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="课堂实录 CSV/JSON/TXT",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="输出前缀；会生成 .txt 和 .json",
    )
    parser.add_argument("--textbook", default="人教版", help="教材版本")
    parser.add_argument("--subject", default="数学", help="学科")
    parser.add_argument("--grade", default="八年级", help="年级")
    parser.add_argument("--chapter", default="第25章 概率初步", help="章节")
    parser.add_argument("--course-name", default="概率统计", help="课程名称")
    parser.add_argument(
        "--teaching-focus",
        default="随机事件、概率的意义、用频率估计概率",
        help="教学重点提示",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("QWEN_SUMMARY_MODEL", "qwen3.8-flash"),
        help="模型名；可用 qwen3.8-flash / qwen3.8-max",
    )
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max-tokens", type=int, default=1500)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument(
        "--print-prompt",
        action="store_true",
        help="只打印提示词，不调用模型",
    )
    args = parser.parse_args(argv)

    context = CourseContext(
        textbook=args.textbook,
        subject=args.subject,
        grade=args.grade,
        chapter=args.chapter,
        course_name=args.course_name,
        teaching_focus=args.teaching_focus,
    )

    try:
        source = Path(args.input).expanduser().resolve()
        if args.print_prompt:
            content = read_transcript(source)
            print(build_prompt(content, context))
            return 0

        settings = Settings.load()
        settings.require_dashscope()

        summarizer = ClassNoteSummarizer(
            api_key=settings.dashscope_api_key,
            base_url=settings.dashscope_base_url,
            model=args.model,
            context=context,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        result = summarizer.get_result(source)
        output_prefix = Path(args.output).expanduser().resolve()
        txt_path, json_path = save_result(result, output_prefix, context, args.model)

        print("课堂总结已生成：")
        print(f"  TXT：{txt_path}")
        print(f"  JSON：{json_path}")
        print(f"  模型：{args.model}")
        print("\n总结正文：\n")
        print(result["content_summary"])
        return 0

    except (OSError, ValueError, SummaryError, json.JSONDecodeError, csv.Error) as exc:
        print(f"生成失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
