# 交付样例说明

本目录是脱敏后的演示结果，可以直接打开查看，也可以作为面试演示材料。

| 文件 | 说明 |
|---|---|
| `test_dialogue.csv` | 三列对话：时间,角色,内容 |
| `discourse_dialogue_classification.txt` | 对话 + 大类 + 小类 |
| `discourse_metrics.csv` | 12 个二级指标 / 4 个一级指标 |
| `discourse_metrics.json` | 指标 JSON + 数据解读 |
| `discourse_interpretation.txt` | 数据解读正文 |
| `discourse_distribution.png` | 一级指标对比 + 二级指标频次图 |
| `course_summary.txt` | 课程内容总结 |
| `comprehensive_assessment.txt` | 综合评价正文 |
| `comprehensive_assessment.json` | 各维度得分、指标、评语 |
| `师生行为.csv` / `师生情绪.csv` | 脱敏聚合指标 |
| `local_weight_vectors.json` | 权重样例 |

## 数据说明

- 不含真实学生姓名、人脸、原始视频；
- 文本为课堂转写片段，已做脱敏；
- 指标为聚合值，不能反推个人；
- 仅用于项目展示与面试演示。

## 演示顺序

1. `test_dialogue.csv`：让面试官看到原始对话；
2. `discourse_metrics.csv`：指标如何落表；
3. `discourse_distribution.png`：一页看结构；
4. `comprehensive_assessment.txt`：最终结论；
5. 打开代码 `01_项目源码/` 讲链路。
