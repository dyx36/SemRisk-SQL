# SemRisk-SQL

## Main results

The paper reports the following execution accuracy (EX, %) for SemRisk-SQL with 32 candidate SQL queries per question.

| Candidate generator | Spider dev | Spider test | BIRD dev |
| --- | ---: | ---: | ---: |
| Qwen3-Coder-Next | 81.5 | 82.8 | 64.0 |
| DeepSeek-V4.1-Flash | 82.3 | 83.7 | 66.5 |
| GPT-6 | 83.0 | 84.2 | 67.0 |
| FINER-SQL | **87.1** | **88.2** | **70.0** |

## Source snapshot

The BIRD dev feature extraction script in this snapshot expects 46,020 candidates for 1,534 questions (30 per question on average). The table above reports the paper's 32-candidate evaluation.

Source snapshot for the 0.6B + 105-feature experiment. The frozen Qwen3-Embedding-0.6B scorer supplies candidate error probabilities. The risk layer discovers conjunctive rules, estimates conditional rule-group statistics, and ranks candidates by truncated-normal VaR.

This snapshot contains the rule discovery, risk aggregation and semantic feature modules. Running the complete experiment requires the original scorer checkpoint, candidate and requirement caches, supporting FINER modules, and evaluation data.
