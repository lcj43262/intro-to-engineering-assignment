# 条件推荐：设计与小组交接

## 目标和当前实现范围

前面提出的替代路线是：用户的初始描述不一定足以支持唯一推荐；如果不同
合理偏好解释会改变选择，输出各条件下的方案与切换边界，由用户作最后取舍。

本次以原 LISTEN-U 为基础做最小扩展，不建立第二套运行框架。
保留 `run_algorithm.py`、`UtilityExperiment`、原模型客户端、原提示词和
`meta/results` JSON 结构。LISTEN-T、实验基类、评分循环和原场景配置不变。

当前实现一个明确的子问题：人为指定一个尚未确定的数值偏好权重，分析它的
整个给定区间；固定其他最终模型权重，求解所有可能胜出的候选及其条件。
这对应“保留不同取舍，不强行只给一个结果”。它不是一般自然语言歧义检测器。

第一版没有自动判定用户描述是否充分，也没有把多个权重同时设为未知。
配置中的区间是开发者指定的分析范围，不是模型发现的用户真实偏好。
固定权重也只是模型给出的一个背景假设，不能声称已获得用户确认。

## 在原源码上的改动

| 位置 | 改动 |
| --- | --- |
| `LISTEN/utility_algorithm.py` | 覆写 `run()`：先执行原循环，开启扩展时在原结果中附加条件推荐 |
| `LISTEN/run_algorithm.py` | 增加 `--conditional`、`--responses-file`，复用原配置/模型接口/结果保存；扩展模式下先筛选已确认约束 |
| `LISTEN/conditional_selection.py` | 一个辅助模块，负责区间求解、确认条件筛选和简短终端展示 |
| `LISTEN/configs/conditional_flights.yml` | 原 YAML 格式的教学场景和扩展参数 |
| `LISTEN/input/conditional_flights.csv` | 两条人工航班样例 |
| `LISTEN/tests/` | 回放响应及正确性、兼容性测试 |

不加 `--conditional` 时不会启用条件推荐和新筛选规则。`--responses-file` 是
独立的测试选项，通过原有 `generate_response(prompt, **kwargs)` 接口回放响应。
真实运行继续使用原 Groq/Gemini 客户端，没有新增 API 抽象或服务。

扩展模式仍记录 `final_winner_idx`，以便对照原模型的点估计；它不代表用户已作
最终选择。新结果以 `decision_type: conditional` 和
`conditional_recommendations` 为准，终端直接展示条件推荐结果。

## 计算方法

沿用原 LISTEN-U 的列归一化方式：

```
x_ij = (原始值_ij - 该列最小值) / (该列最大值 - 该列最小值)
```

常量列统一为零。设尚未明确的属性为 k，其权重为 w，其余权重来自原迭代末轮：

```
U_i(w) = sum(weight_j * x_ij, j != k) + w * x_ik
       = a_i + b_i * w
```

候选 i 成为最优需要对所有候选 j 都满足：

```
(b_i - b_j) * w >= a_j - a_i
```

每个比较给出一个上界、下界或者不可行条件。将这些条件与配置范围求交，
就是 i 的适用区间。n 个候选两两比较，复杂度 O(n²)，对课程的小规模航班数据
足够；不需要训练模型、求解器或新的依赖。使用标准库 `Fraction` 保存精确边界，
例如 `-2/3`；所有有限边界包含等号，保留并列、相同属性的候选和只在一个点
成立的候选。不使用离散权重采样，因此不会仅因采样步长漏掉窄区间。

这仍是原 U 的线性评分范式，不能据此声称已经解决非线性偏好问题。
项目的变化是保留未明确取舍并改变推荐输出形式。

### 金额边界

在价格、到达时间两属性情况下，设价格权重 wp < 0，到达时间权重 w <= 0：

```
λ = (-w / -wp) * 价格跨度 / 到达时间跨度（小时）
```

这把同一个效用比较改写成最小化 `价格 + λ × 相对到达小时数`。
λ 的单位是金额/小时。人工样例中，A 650 元、18:00 到达，B 500 元、20:00
到达，价格权重为 -1。w=-1 时并列，对应 λ=75 元/小时，即提前两小时多付
150 元的边界。w 越负，早到越重要。

只有当其他属性的评分贡献恒定，且价格权重为负、时间和价格跨度非零、
变量范围非正、单位配置明确时，程序才输出金额换算。否则输出原始归一化
权重边界，`money_conversion_available` 为 false；不能把多属性收益都说成
“提前到达值多少钱”。数据币种与时间单位由数据负责人确认。

## 运行与 API 交接

在 `LISTEN/` 目录，沿用 `environment.yml` 环境。

### 无 API 的回放联调

```bash
python run_algorithm.py --algo utility --scenario conditional_flights --conditional \
  --iterations 1 --responses-file tests/fixtures/conditional_utility_responses.json
```

fixture 是 JSON 列表，每一项是一轮原格式模型响应；必须至少有与 iterations
相同数量的条目。每个响应仍使用原有 `weights`、`formula`、`description`。
回放结果标记 `api_model: recorded`、`external_api_calls: 0`，不是实测大模型结果。

### 接入已有真实 API

```bash
python run_algorithm.py --algo utility --scenario conditional_flights --conditional \
  --iterations 3 --api-model groq --model-name <负责API的同学确认的模型名称>
```

使用 `--api-model gemini` 可选择原 Gemini 客户端。密钥仍用原 `.env` 或环境
变量 `GROQ_API_KEY`、`GEMINI_API_KEY` / `GOOGLE_API_KEY`，不要写进 YAML。
按原环境安装对应 SDK。无需修改 `conditional_selection.py`，API 负责人主要
验证模型名、密钥、额度和原响应格式。当前没有进行真实在线 API 验证。

条件区间计算本身不增加模型调用次数；它复用末轮权重。原客户端重试可能
产生额外 HTTP 请求，原 `iterations` 不能直接当作含重试的请求总数。

`--conditional` 第一版仅支持 `--algo utility`。T 的字母比较响应没有可供区间
分析的线性权重，不把同一段代码强行套到 T 上。

## 数据与参数交接

数据同学优先复制现有航班场景 YAML 调整，不需要新建运行入口。增加：

```yaml
conditional_selection:
  field: arrival_seconds
  min_weight: null
  max_weight: 0
  price_field: price
  currency: USD
  seconds_per_hour: 3600
  scope_note: 价格与到达时间的取舍
  confirmed_constraints:
    - {field: origin, op: "==", value: ITH}
    - {field: destination, op: "==", value: IAD}
    - {field: stops, op: "<=", value: 0}
```

- `field` 必须是原 `metric_columns` 中的数值列，且末轮响应含该权重。
- `null` 表示对应方向无界；`min_weight <= max_weight`。有限小数或分数字符串均可。
- `arrival_seconds` 必须保留日期偏移并采用同一目的地参考时间；跨日不能只取当天秒数。
- `currency` 只声明单位，不执行汇率换算。混合币种应由数据同学先转换。
- 建议保留原 `unique_id`。结果同时保存重置后的 `winner_idx` 与
  `source_row_indices` 映射，后者指向输入 CSV 的零基行号。
- 硬条件只来自人工核实的 `confirmed_constraints`，支持数值 `<=`/`>=`、
  字符串 `==`/`!=`、字符串列表 `in`。“不要太晚”不自动转成某个到达截止时间。
- 约束字段不存在、数据缺失或非有限数值会报错，不静默删除；无可行候选时在
  模型调用前停止，不自动放宽条件。
- 原航班数据含多个其他数值属性。保留这些属性时，结果是“其他模型权重固定”
  条件下的分析。如果只做价格/时间，要先说明并控制其他条件，再调整
  `metric_columns`；不能为了展示结果而默默忽略其他真实需求。
- 为保证首轮也包含用户描述，示例沿用原 `section_order` 配置，设为
  `[persona, attributes, priorities]`；原版默认首轮提示词存在不注入 mode 描述的行为。

## 结果与材料交接

JSON 仍保存在 `outputs/<tag>/`，扩展结果文件名包含 `conditional1`，避免与
原算法同参数运行混淆。新内容在：

```
results.decision_type
results.conditional_recommendations.field
results.conditional_recommendations.fixed_weights
results.conditional_recommendations.domain
results.conditional_recommendations.regions
results.conditional_recommendations.boundaries
results.conditional_recommendations.source_row_indices
```

每个 region 给出方案属性、适用权重区间和可用时的金额/小时区间。
boundary 给出切换点及并列方案；可换算金额时，`tradeoffs` 还给出提前小时数
及多付金额。`model_weight_reference_only` 只是末轮模型的
那个点，不是用户确认的取舍。`status: invariant` 表示所分析范围内最优集合不变，
并不表示任意偏好下都只有同一方案。

材料同学可用人工 A/B 示例演示原 U 的单一推荐和扩展后的条件集合。报告需区分
人工数据、回放响应和真实 API 结果。原论文 NAR/GTU 不能直接评价条件集合，
所以扩展运行将它们置 null。不要把集合里含有一个好方案当作总体准确率提高。

## 验证方法

```bash
python -m pytest tests/test_conditional_selection.py -q
python -m pytest tests/ -q
```

重点验证：75 元/小时示例；中间折中方案；三方并列与单点区间；常量列；
相同属性方案；跨日时间；无界/有限范围；约束与坏数据；多属性时拒绝不当
金额换算；随机小数据上与逐项直接计算得分对照；原入口开关兼容和零 API 回放。

这是算法正确性和接口验证，不是用户研究，也不证明条件展示一定提升决策体验。
后续实测应记录推荐集合大小、条件正确性、调用次数和用户能否理解具体取舍。
