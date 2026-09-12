"""Natural Language Inference (NLI) entailment, contradiction, and neutral scorer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

NLILabel = Literal["entailment", "contradiction", "neutral"]


@dataclass(frozen=True)
class NLIScore:
    """Probability distribution over NLI relationships for a (premise, hypothesis) pair."""

    entailment: float
    contradiction: float
    neutral: float
    label: NLILabel

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class NLIChecker:
    """Evaluates whether a premise supports, contradicts, or is neutral to a hypothesis."""

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-small",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(
            self.device
        )
        self.model.eval()
        self._label_indices = self._resolve_label_indices()

    def _resolve_label_indices(self) -> dict[NLILabel, int]:
        id2label = getattr(self.model.config, "id2label", None) or {}
        mapping: dict[NLILabel, int] = {}
        for idx, raw_label in id2label.items():
            lower = str(raw_label).lower()
            if "entail" in lower:
                mapping["entailment"] = int(idx)
            elif "contra" in lower:
                mapping["contradiction"] = int(idx)
            elif "neutral" in lower:
                mapping["neutral"] = int(idx)

        # Standard DeBERTa-v3 NLI fallback: 0=contradiction, 1=entailment, 2=neutral
        if len(mapping) != 3:
            return {"contradiction": 0, "entailment": 1, "neutral": 2}
        return mapping

    def predict(self, premise: str, hypothesis: str) -> NLIScore:
        """Score a single (premise, hypothesis) pair."""
        return self.predict_batch([(premise, hypothesis)])[0]

    def predict_batch(self, pairs: list[tuple[str, str]]) -> list[NLIScore]:
        """Score a batch of (premise, hypothesis) pairs."""
        if not pairs:
            return []

        premises = [p for p, _ in pairs]
        hypotheses = [h for _, h in pairs]
        inputs = self.tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().tolist()

        ent_idx = self._label_indices["entailment"]
        con_idx = self._label_indices["contradiction"]
        neu_idx = self._label_indices["neutral"]

        results: list[NLIScore] = []
        for row in probs:
            ent = float(row[ent_idx])
            con = float(row[con_idx])
            neu = float(row[neu_idx])
            label: NLILabel = max(
                (("entailment", ent), ("contradiction", con), ("neutral", neu)),
                key=lambda item: item[1],
            )[0]
            results.append(
                NLIScore(
                    entailment=ent,
                    contradiction=con,
                    neutral=neu,
                    label=label,
                )
            )
        return results
