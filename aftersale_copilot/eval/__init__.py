"""评估层：两类指标，两种口径。

    runner.py     决策质量：规则基线 vs 模型（gold.jsonl，12 条）
    retrieval.py  检索质量：recall@k / MRR / 拒答准确率（rag_gold.jsonl，38 条）

共同点：都同时给出基线，避免"只报模型分数"的自欺。
"""
