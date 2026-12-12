# 项目源码说明

## 文件职责

| 文件 | 作用 |
|---|---|
| `video_audio.py` | 视频→音频，FFmpeg 查找、媒体探测、临时文件替换 |
| `asr.py` | 阿里云 Qwen-ASR / 讯飞 LFASR 封装 |
| `build_dialogue.py` | 解析讯飞 `lattice2`，生成对话/段落 JSON |
| `llm_repair.py` | Qwen 文本修复 + 角色修正，按 index 对齐 |
| `discourse_analyzer.py` | 12 类话语分类、正则清洗、频次统计、图表 |
| `discourse_summary.py` | 打印老师截图格式的汇总表 |
| `build_discourse_report.py` | 生成 TXT/CSV/JSON + 数据解读 |
| `content_summary.py` | 课程内容总结 |
| `comprehensive_assessment.py` | 加权评分 + 综合评价 |
| `main.py` | 视频分离/转写 CLI |
| `config.py` | `.env` 读取 |

## 运行顺序

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

python main.py test.mp4 --force
python audio_to_data.py --role-type 1
python llm_repair.py --input output/test_dialogue_role.json --level paragraphs
python build_discourse_report.py
python discourse_analyzer.py
python comprehensive_assessment.py
```

## 注意

- 不要把 `.env` 提交；
- 需要 `output/` 目录（脚本会自动创建）；
- 没有 API Key 时，只能跑 `video_audio.py` 和离线测试；
- `comprehensive_assessment.py` 默认教学话语得分 51.94，需按自己的 9 类指标调整。
