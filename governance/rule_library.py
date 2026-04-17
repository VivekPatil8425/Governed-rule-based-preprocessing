"""
YAML-backed rule library for governed preprocessing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def _is_numeric_dtype(dtype_str: str) -> bool:
    s = str(dtype_str).lower()
    return any(x in s for x in ("int", "float", "uint", "decimal", "bool"))


def _dtype_matches(actual: str, expected: Optional[str]) -> bool:
    if expected is None:
        return True
    if expected == "numeric":
        return _is_numeric_dtype(actual)
    if expected == "categorical":
        return not _is_numeric_dtype(actual)
    return str(actual) == str(expected)


def _compare_threshold(actual: Optional[float], spec: Any) -> bool:
    """Evaluate actual against YAML threshold specs like '<=0.05', '>0.4', or null."""
    if spec is None:
        return True
    if actual is None:
        return False
    if isinstance(spec, (int, float)):
        return abs(float(actual) - float(spec)) < 1e-12

    s = str(spec).strip()
    m = re.match(r"^(<=|>=|<|>)\s*([0-9.eE+-]+)$", s)
    if not m:
        return False
    op, rhs = m.group(1), float(m.group(2))
    if op == "<=":
        return actual <= rhs
    if op == ">=":
        return actual >= rhs
    if op == "<":
        return actual < rhs
    if op == ">":
        return actual > rhs
    return False


@dataclass
class RuleCondition:
    column: Optional[str] = None
    dtype: Optional[str] = None
    missing_rate: Any = None
    skewness: Any = None
    outlier_rate: Any = None
    cardinality: Any = None
    distribution_type: Optional[str] = None
    domain_field: Optional[str] = None
    domain_values: Optional[List[Any]] = None

    def matches(self, col_dict: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> bool:
        context = context or {}
        name = col_dict.get("name")
        if self.column is not None and name != self.column:
            return False
        if not _dtype_matches(col_dict.get("dtype", ""), self.dtype):
            return False
        if not _compare_threshold(col_dict.get("missing_rate"), self.missing_rate):
            return False
        sk = col_dict.get("skewness")
        if self.skewness is not None:
            if sk is None:
                return False
            if not _compare_threshold(abs(float(sk)), self.skewness):
                return False
        if not _compare_threshold(col_dict.get("outlier_rate"), self.outlier_rate):
            return False
        card = col_dict.get("cardinality")
        if self.cardinality is not None:
            if card is None:
                return False
            if not _compare_threshold(float(card), self.cardinality):
                return False
        if self.distribution_type is not None:
            if col_dict.get("distribution_type") != self.distribution_type:
                return False
        if self.domain_field and self.domain_values:
            val = context.get(self.domain_field)
            if val not in self.domain_values:
                return False
        return True


@dataclass
class RuleAction:
    type: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    groupby: Optional[str] = None


@dataclass
class RuleJustification:
    statistical: str = ""
    domain: Optional[str] = None
    validated_by: Optional[str] = None
    references: List[Any] = field(default_factory=list)


@dataclass
class PreprocessingRule:
    rule_id: str
    stage: str
    priority: int
    condition: RuleCondition
    action: RuleAction
    justification: RuleJustification
    confidence_score: float
    version: str = "1.0"
    created_date: Optional[str] = None
    author: Optional[str] = None
    status: str = "active"
    dependencies: List[str] = field(default_factory=list)
    conflicts_with: List[str] = field(default_factory=list)
    domain: str = "general"


def _parse_condition(d: Dict[str, Any]) -> RuleCondition:
    return RuleCondition(
        column=d.get("column"),
        dtype=d.get("dtype"),
        missing_rate=d.get("missing_rate"),
        skewness=d.get("skewness"),
        outlier_rate=d.get("outlier_rate"),
        cardinality=d.get("cardinality"),
        distribution_type=d.get("distribution_type"),
        domain_field=d.get("domain_field"),
        domain_values=d.get("domain_values"),
    )


def _parse_action(d: Dict[str, Any]) -> RuleAction:
    return RuleAction(
        type=d.get("type", ""),
        parameters=d.get("parameters") or {},
        groupby=d.get("groupby"),
    )


def _parse_justification(d: Dict[str, Any]) -> RuleJustification:
    return RuleJustification(
        statistical=d.get("statistical") or "",
        domain=d.get("domain"),
        validated_by=d.get("validated_by"),
        references=d.get("references") or [],
    )


def rule_from_dict(d: Dict[str, Any]) -> PreprocessingRule:
    return PreprocessingRule(
        rule_id=d["rule_id"],
        stage=d["stage"],
        priority=int(d.get("priority", 0)),
        condition=_parse_condition(d.get("condition") or {}),
        action=_parse_action(d.get("action") or {}),
        justification=_parse_justification(d.get("justification") or {}),
        confidence_score=float(d.get("confidence_score", 0.0)),
        version=str(d.get("version", "1.0")),
        created_date=d.get("created_date"),
        author=d.get("author"),
        status=d.get("status", "active"),
        dependencies=list(d.get("dependencies") or []),
        conflicts_with=list(d.get("conflicts_with") or []),
        domain=d.get("domain") or "general",
    )


class RuleLibrary:
    def __init__(
        self,
        rule_library_path: Optional[str] = None,
        rule_files: Optional[List[str]] = None,
    ):
        self.rules: Dict[str, PreprocessingRule] = {}
        base = Path(__file__).resolve().parent / "rules"
        path = Path(rule_library_path) if rule_library_path else base
        if path.is_file():
            self._load_file(path)
        elif path.is_dir():
            selected: Optional[set[str]] = set(rule_files) if rule_files else None
            all_candidates = list(sorted(path.glob("*.yaml"))) + list(sorted(path.glob("*.yml")))
            for f in all_candidates:
                if selected is not None and f.name not in selected:
                    continue
                self._load_file(f)
        else:
            if rule_library_path:
                raise FileNotFoundError(f"Rule library path not found: {path}")

    def _load_file(self, file_path: Path) -> None:
        with open(file_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not data:
            return
        for item in data:
            if not isinstance(item, dict):
                continue
            rule = rule_from_dict(item)
            self.rules[rule.rule_id] = rule

    def get_rule(self, rule_id: str) -> Optional[PreprocessingRule]:
        return self.rules.get(rule_id)

    def add_rule(self, rule: PreprocessingRule) -> None:
        self.rules[rule.rule_id] = rule

    def get_rules_by_domain(self, domain: str) -> List[PreprocessingRule]:
        out: List[PreprocessingRule] = []
        for r in self.rules.values():
            if r.domain == domain or r.domain == "general":
                out.append(r)
        return out

    def get_rules_by_stage(self, stage: str) -> List[PreprocessingRule]:
        return [r for r in self.rules.values() if r.stage == stage]
