# Answer Quality & Citation Grounding Analysis

## Why Normalized Exact Match (EM) Is `0.0000`
1. **Evaluation Implementation Verified:** `_norm_em()` in `real_world_validation.py` normalizes both `prediction` and `gold_answer` to lowercase alphanumeric tokens and checks exact full-string equality (`p == g`).
2. **Root Cause (Generative Verbosity vs. Extractive Span):** `llama3.2` was prompted to write a natural full-sentence answer with inline `[Source N]` citations (e.g., *"The Normans gave their name to Normandy... [Source 1]"*), whereas SQuAD 2.0 and HotpotQA gold answers are short extractive spans (e.g., `Normans`, `10th and 11th centuries`, `yes`). Because a 25-word cited sentence never equals a 2-word gold span verbatim, `EM = 0.0000` even when the answer is factually accurate.
3. **Why `answer_correctness` Is Marked `N/A`:** Without human annotation or a validated semantic equivalence judge, neither `EM`, `token_f1`, nor keyword containment can reliably establish factual correctness of free-form LLM prose.

## Sample Answerable Comparisons (`raw_predictions.csv`)
- **squad_572fce13a23a5019007fca14** (`token_f1=0.2632`, `em=0.0`)
  - Gold: `in the relevant committee or committees`
  - LLM: `Stage 1 bills are typically lodged in the whole Parliament for a full debate in the chamber on the general principles of the bill, initially taking place in rel...`
- **squad_57096f37200fba1400367fe9** (`token_f1=0.5455`, `em=0.0`)
  - Gold: `not`
  - LLM: `No, BSkyB does not carry any control over the picture quality of a channel [Source 1]....`
- **squad_5730ac782461fd1900a9cf75** (`token_f1=0.1852`, `em=0.0`)
  - Gold: `after the Franco-German War`
  - LLM: `The second German Empire was founded after the Franco-German War, but the exact date is not specified in the provided context passages. However, it is mentioned...`
- **squad_571cebc05efbb31900334e4a** (`token_f1=0.1905`, `em=0.0`)
  - Gold: `oxidant`
  - LLM: `Oxygen is the oxidant, not the fuel, but the source of most of the chemical energy released in combustion....`
- **squad_5705fd8475f01819005e7842** (`token_f1=0.0`, `em=0.0`)
  - Gold: `topographic`
  - LLM: `The type of landscapes other than geologic and natural ecosystem landscapes that can be found in southern California include urban landscapes, such as large, sp...`
