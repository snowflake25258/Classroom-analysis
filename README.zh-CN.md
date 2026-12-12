# 课堂分析 · AI 教学评价流水线

把课堂视频转成可检索、可统计、可解释的教学数据。

```text
视频 → 音频 → ASR → 对话 → LLM 修复 → 话语分类 → 指标 → 加权评分 → 评价报告
```

> 这是求职作品集，不是生产级 SaaS。重点在端到端、可复现、可解释的 AI 数据链路。

## 能力

- FFmpeg 分离 16k 单声道音频；
- 讯飞 LFASR 长音频转写；
- 解析 `lattice2`，生成带时间戳/角色的段落与对话；
- Qwen 修复 ASR 噪声与角色；
- 12 类话语分类、4 个一级指标；
- 频次/占比/优质课基准/图表；
- 加权欧氏距离评分；
- 内容总结、数据解读、综合评价。

## 实测

| 项 | 值 |
|---|---|
| 视频 | 7 分 43.9 秒 |
| 音频 | 463.93 秒，16kHz 单声道，3.54MB |
| ASR 段落 | 123 |
| 对话 | 54 轮 |
| 分类输入 | 119 |
| 有效分类 | 82 |
| 知识理解 | 76.8% |
| 表达交流 | 13.4% |
| 实践应用 | 8.5% |
| 创造迁移 | 1.2% |
| 行为得分 | 89.63 |
| 教学话语得分 | 51.94 |
| 情绪得分 | 76.54 |
| 综合得分 | 72.70 |

![分类图](04_交付样例/discourse_distribution.png)

## 快速开始

```powershell
cd 01_项目源码
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

填入自己的 Key 后：

```powershell
python main.py test.mp4 --force
python audio_to_data.py --role-type 1
python llm_repair.py --input output/test_dialogue_role.json --level paragraphs
python build_discourse_report.py
python discourse_analyzer.py
python comprehensive_assessment.py
```

## 文档

- [系统架构](02_文档/02_系统架构.md)
- [数据流程与契约](02_文档/03_数据流程与数据契约.md)
- [部署运维](02_文档/04_部署运维手册.md)
- [测试报告](02_文档/05_测试方案与测试报告.md)
- [数据字典与指标](02_文档/07_数据字典与指标定义.md)
- [安全与隐私](02_文档/08_安全合规与隐私.md)

## 设计亮点

1. 兼容讯飞 `status=-1 / failType=11` 但已有 lattice 的情况；
2. LLM 输出按 index 对齐，时间只取原始值，漏项/空值兜底；
3. 加权欧氏距离评分，公式与基准可追溯；
4. 离线测试不依赖外部 API；
5. Qwen-Flash 默认 + 120 秒切片 + 分类缓存，控制成本。

## 边界

- 没有人工金标，不宣称分类准确率；
- 教学话语得分依赖 9 类“话语形式”CSV，样例用 51.94；
- 视觉分析（姿态/表情/抬头率）不在本仓库；
- 老师原始 Flask/视觉工程、模型权重、课堂视频、学生数据均不包含；
- 不含任何真实 API Key。

## License

MIT；第三方框架、数据、模型权重版权归原方。
