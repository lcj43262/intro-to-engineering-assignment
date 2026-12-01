# 工程导论课程作业

基于 [AdamJovine/LISTEN](https://github.com/AdamJovine/LISTEN) 的课程改进项目。
原始源码位于 `LISTEN/`，保留上游目录结构、README 和 MIT 许可证。
导入版本为上游提交 `001e16a`。新增内容是课程原型，不属于原论文已经验证的结论。

本次改进：用户的初始描述未必足以支持唯一选择。因此在原 LISTEN-U
归一化加权评分上，允许一个未明确的偏好权重在给定范围内变化，输出每个
方案成立的条件及切换边界。价格与到达时间的两属性示例可换算为金额/小时。

## 运行示例

使用原项目的 Python 3.11 环境，依赖仍见 `LISTEN/environment.yml`。
下面的回放演示只需要 pandas、numpy、PyYAML，不需要 API 密钥。

```bash
cd LISTEN
python run_algorithm.py --algo utility --scenario conditional_flights --conditional \
  --iterations 1 --responses-file tests/fixtures/conditional_utility_responses.json
```

预期：A 为 650 元、18:00 到达，B 为 500 元、20:00 到达。提前一小时的价值
超过 75 元时选 A，低于 75 元时选 B，等于 75 元时两者均可。
数据和模型响应均为人工教学样例。

结果仍保存到原有 `LISTEN/outputs/<scenario>/` JSON 中。
完整运行方式、设计假设、字段约定和分工交接见
[设计与交接说明](docs/conditional_selection.md)。

## 测试

```bash
cd LISTEN
python -m pytest tests/test_conditional_selection.py -q
python -m pytest tests/ -q
```

原项目复现方法继续参见 [原作者 README](LISTEN/README.md)。
