# CS-534 Resume AI Involvement Classification

This project studies whether machine learning models can distinguish four levels of AI involvement in résumé writing:

1. Human-written original résumé
2. Lightly AI-edited résumé
3. Heavily AI-rewritten résumé
4. Fully AI-drafted résumé from factual notes

The project uses matched résumé groups: each source résumé has four versions, and all four versions remain in the same train, validation, or test split to avoid leakage.

## Main Results

The final reviewed experiment used 204 source groups and 816 documents. Four unresolved source groups were excluded during privacy review.

| Model | Original Macro-F1 | Controlled Macro-F1 |
|---|---:|---:|
| MiniLM | 0.654 | 0.566 |
| BGE Small | 0.699 | 0.652 |
| OpenAI text-embedding-3-large | 0.772 | 0.775 |

OpenAI text-embedding-3-large performed best and remained stable after controlling for length and formatting.

## Bias and Shortcut Check

A shape-only classifier using features such as line count, bullet count, length, punctuation, and redaction-marker counts achieved 0.685 macro-F1 on original text. This shows that original-text results are partly influenced by formatting and dataset artifacts. After text controls, the shape-only baseline dropped to 0.487, while OpenAI remained at 0.775.

## Report Assets

Curated report figures and tables are stored under:

```text
resume-classification/report_assets/
q


eof
