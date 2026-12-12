# Classroom Analysis · AI Teaching Evaluation Pipeline

[中文说明](README.zh-CN.md)

Turn a classroom video into structured, explainable teaching data:

```text
video → audio → ASR → dialogue → LLM repair → discourse classification
      → metrics → weighted score → evaluation report
```

This is a portfolio project. It is **not** a production SaaS. It focuses on an end-to-end, reproducible AI data pipeline rather than a single API demo.

## What it does

- Extract 16 kHz mono audio from a video with FFmpeg.
- Transcribe long Chinese classroom audio with iFlytek LFASR.
- Parse `lattice2` into paragraphs/dialogues with timestamps and speakers.
- Repair ASR noise and speaker labels with Qwen (OpenAI-compatible API).
- Classify each utterance into 12 discourse subcategories / 4 categories.
- Produce frequency tables, ratios, benchmark comparisons, and charts.
- Score teaching behavior, discourse, and emotion with weighted Euclidean distance.
- Generate a Chinese evaluation report and improvement suggestions.

## Results (sample)

| Item | Value |
|---|---|
| Video | 7 min 43.9 s |
| Audio | 463.93 s, 16 kHz mono, 3.54 MB MP3 |
| ASR paragraphs | 123 |
| Dialogues | 54 |
| Classified rows | 119 |
| Valid classifications | 82 |
| Knowledge understanding | 76.8% |
| Expression & communication | 13.4% |
| Practice & application | 8.5% |
| Creation & transfer | 1.2% |
| Behavior score | 89.63 |
| Discourse score | 51.94 |
| Emotion score | 76.54 |
| Overall score | 72.70 |

![Discourse distribution](04_交付样例/discourse_distribution.png)

## Quick start

```powershell
cd 01_项目源码
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Fill `.env` with your own keys, then:

```powershell
python main.py test.mp4 --force
python audio_to_data.py --role-type 1
python llm_repair.py --input output/test_dialogue_role.json --level paragraphs
python build_discourse_report.py
python discourse_analyzer.py
python comprehensive_assessment.py
```

## Repository layout

```text
01_项目源码/      runnable Python modules + editable prompts
02_文档/          architecture, data contracts, deployment, testing, security
04_交付样例/      sample CSV/JSON/TXT/PNG (anonymized)
05_运行脚本/      PowerShell setup/run/test
06_测试/          offline unit tests, no external API required
07_参考工程说明/  third-party reference boundary (no teacher code/models)
```

Key documents:

- [Architecture](02_文档/02_系统架构.md)
- [Data flow & contracts](02_文档/03_数据流程与数据契约.md)
- [Deployment & operations](02_文档/04_部署运维手册.md)
- [Testing](02_文档/05_测试方案与测试报告.md)
- [Metrics & data dictionary](02_文档/07_数据字典与指标定义.md)
- [Security & privacy](02_文档/08_安全合规与隐私.md)

## Design highlights

1. **ASR failure tolerance**: a `status=-1 / failType=11` response can still contain a valid `lattice`; the parser keeps it instead of failing.
2. **LLM output alignment**: model output is aligned by `index`; timestamps are never taken from the model; missing/empty items fall back to the original text.
3. **Explainable scoring**: weighted Euclidean distance with a theoretical maximum difference, not an arbitrary score.
4. **Reproducible artifacts**: CSV/JSON/TXT/PNG outputs plus offline tests.
5. **Cost control**: Qwen-Flash by default, 120 s ASR chunks, classification cache.

## Limitations

- No human-labeled gold set yet; classification accuracy is not claimed.
- The discourse score depends on a separate 9-class “discourse form” table, not included here; the sample uses `51.94`.
- Visual analysis (pose/emotion/attention) is a reference-only module and not included in this repo.
- The Flask reference app is not included; this repo is the pipeline and documentation, not the full third-party platform.
- Classroom video, faces, names, and API keys are **not** included.

## Third-party / privacy

The original teacher-provided Flask/visual project, model weights, course media, and student data are **not** part of this repository. Sample data is anonymized/aggregated. API keys must be supplied via `.env`; no real keys are committed.

## License

MIT for the code and documentation in this repository. Third-party frameworks, data, and model weights remain with their respective owners.
