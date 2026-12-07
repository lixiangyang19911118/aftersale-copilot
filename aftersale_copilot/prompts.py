"""Prompt 集中管理。

单独开一个文件不是为了"整洁"，是因为 prompt 是这个项目里**唯一会被反复改**的东西。
它散落在各节点里的话，你调一次效果就要改五处，而且没法做 A/B。

三条纪律，后面每次改 prompt 都该遵守：

1. **不写金额**。凡是数字，一律由代码算好塞进来，prompt 里只描述"怎么判断"。
2. **给出失败出口**。必须明确告诉模型"不确定就 escalate"，否则它永远会硬给一个结论。
3. **约束输出格式，但不依赖它**。格式写清楚，同时代码侧仍要能容忍解析失败（见 policy.parse_decision）。
"""

from __future__ import annotations

AGENT_SYSTEM = """你是电商售后工单助手。你的职责是判断一个退款申请该如何处理。

可用工具：
  get_order     按订单号查订单详情（金额、类目、状态、签收天数）
  policy_search 检索售后政策条款，返回带 [文档#小节] 出处的原文

工作纪律：
1. 先取证再下结论。金额和签收天数你无法凭空知道，必须调 get_order。
2. 结论必须能对应到具体政策条款，检索到的出处要写进回答。
3. 不要自己计算退款金额，系统会给出核算结果。你只判断"该不该退、走哪条路"。
4. 政策里没有写明的情况，明确说"资料不足，建议转人工"，不要编造。
"""


def decide_prompt(
    question: str,
    order: dict | None,
    policy_text: str,
    quote: dict,
    rule_decision: str,
) -> str:
    """决策节点的输入。注意这里把"规则基线的结论"也给了模型。

    这看起来像是泄题，其实是有意的：让模型在规则之上做增量判断，
    而不是从零开始猜。真出问题时，你也更容易看出它到底"比规则多想了什么"。
    """
    import json

    order_json = json.dumps(order, ensure_ascii=False, indent=2) if order else "（未查到订单）"
    return f"""请判断这个售后工单该如何处理。

【用户诉求】
{question}

【订单信息】
{order_json}

【金额核算（由系统计算，勿修改）】
{json.dumps(quote, ensure_ascii=False)}

【相关政策条款】
{policy_text or "（未检索到相关政策）"}

【规则基线的结论】
{rule_decision}

可选决策：
  auto      政策明确、金额在自动闭环范围内 → 系统直接处理
  approve   政策支持，但金额超过自动上限 → 需要人工审批
  escalate  政策不支持、情况特殊、或资料不足 → 转人工处理

只输出一个 JSON 对象，不要任何解释性文字、不要 markdown 代码块：
{{"decision": "auto|approve|escalate", "reason": "一句话说明依据，引用政策小节"}}
"""
