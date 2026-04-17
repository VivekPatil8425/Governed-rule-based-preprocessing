"""
Decision Layer - Layer 3
Applies domain policies and makes final decisions on which rules to execute.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from core.rule_matcher import RuleMatch


def _why_rule_not_selected(winner: RuleMatch, loser: RuleMatch) -> str:
    """Human-readable tie-break explanation (matches RuleMatcher.resolve_conflicts)."""
    wp, lp = winner.rule.priority, loser.rule.priority
    if lp < wp:
        return (
            f"lower rule priority ({lp} vs {wp}); "
            "conflict policy selects the candidate with the higher priority value"
        )
    if lp == wp:
        return (
            f"same priority ({wp}) but lower match_score "
            f"({loser.match_score:.3f} vs {winner.match_score:.3f})"
        )
    return (
        "did not win conflict resolution (e.g. filtered by conflicts_with "
        "or a different non-conflicting subset)"
    )


class DecisionStatus(Enum):
    """Status of a decision"""
    APPROVED = "approved"
    REJECTED = "rejected"
    PENDING_REVIEW = "pending_review"
    FLAGGED = "flagged"
    AUTO_APPROVED = "auto_approved"


@dataclass
class Decision:
    """A decision about applying a rule"""
    rule_match: RuleMatch
    status: DecisionStatus
    confidence: float
    justification: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    reviewer: Optional[str] = None
    override_reason: Optional[str] = None
    # Glass-box provenance (rule library + conflict alternatives)
    rule_statistical_justification: str = ""
    rule_domain_justification: str = ""
    rule_library_confidence: float = 0.0
    alternatives_considered: List[Dict[str, Any]] = field(default_factory=list)
    why_provenance: str = ""

    def alternatives_summary(self) -> str:
        if not self.alternatives_considered:
            return "— (no competing rule matched this column for the same stage)"
        parts = []
        for a in self.alternatives_considered:
            rid = a.get("rule_id", "")
            reason = a.get("reason_not_selected", "")
            parts.append(f"{rid}: {reason}")
        return " | ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'rule_id': self.rule_match.rule.rule_id,
            'column': self.rule_match.column,
            'stage': self.rule_match.rule.stage,
            'action': self.rule_match.rule.action.type,
            'status': self.status.value,
            'match_confidence': self.confidence,
            'rule_library_confidence': self.rule_library_confidence,
            'policy_justification': self.justification,
            'rule_statistical_justification': self.rule_statistical_justification,
            'rule_domain_justification': self.rule_domain_justification or "",
            'why_provenance': self.why_provenance,
            'alternatives_considered': self.alternatives_considered,
            'alternatives_summary': self.alternatives_summary(),
            'timestamp': self.timestamp,
            'reviewer': self.reviewer,
            'override_reason': self.override_reason
        }


class DomainPolicy:
    """Base class for domain-specific policies"""
    
    def __init__(self, domain: str):
        self.domain = domain
    
    def evaluate(self, rule_match: RuleMatch, context: Dict[str, Any]) -> Decision:
        """
        Evaluate whether a rule should be applied
        
        Args:
            rule_match: Matched rule to evaluate
            context: Additional context for decision
            
        Returns:
            Decision object
        """
        raise NotImplementedError


class HealthcareDomainPolicy(DomainPolicy):
    """Healthcare-specific policies"""
    
    def __init__(self):
        super().__init__("healthcare")
        
        # Critical columns that require review
        self.critical_columns = [
            'diagnosis', 'medication', 'treatment', 
            'vital_signs', 'lab_results'
        ]
        
        # Minimum confidence for auto-approval
        self.auto_approve_threshold = 0.85
    
    def evaluate(self, rule_match: RuleMatch, context: Dict[str, Any]) -> Decision:
        """Evaluate rule for healthcare domain"""
        rule = rule_match.rule
        column = rule_match.column
        
        # Check if column is critical
        is_critical = any(crit in column.lower() for crit in self.critical_columns)
        
        # High missing rate - always flag for review
        if rule.stage == 'imputation':
            col_profile = context.get('column_profile', {})
            missing_rate = col_profile.get('missing_rate', 0)
            
            if missing_rate > 0.3:
                return Decision(
                    rule_match=rule_match,
                    status=DecisionStatus.PENDING_REVIEW,
                    confidence=rule_match.match_score,
                    justification=f"High missing rate ({missing_rate:.1%}) in healthcare data requires expert review"
                )
        
        # Critical columns require review
        if is_critical and rule_match.match_score < 0.9:
            return Decision(
                rule_match=rule_match,
                status=DecisionStatus.PENDING_REVIEW,
                confidence=rule_match.match_score,
                justification=f"Critical healthcare column '{column}' requires expert review"
            )
        
        # Auto-approve high confidence rules
        if rule_match.match_score >= self.auto_approve_threshold:
            return Decision(
                rule_match=rule_match,
                status=DecisionStatus.AUTO_APPROVED,
                confidence=rule_match.match_score,
                justification=f"High confidence ({rule_match.match_score:.2f}) and validated rule"
            )
        
        # Medium confidence - flag for review
        if rule_match.match_score >= 0.7:
            return Decision(
                rule_match=rule_match,
                status=DecisionStatus.FLAGGED,
                confidence=rule_match.match_score,
                justification=f"Medium confidence - recommend review before execution"
            )
        
        # Low confidence - reject
        return Decision(
            rule_match=rule_match,
            status=DecisionStatus.REJECTED,
            confidence=rule_match.match_score,
            justification=f"Low confidence ({rule_match.match_score:.2f}) - rule not suitable"
        )


class FinanceDomainPolicy(DomainPolicy):
    """Finance-specific policies"""
    
    def __init__(self):
        super().__init__("finance")
        
        # Critical financial columns
        self.critical_columns = [
            'amount', 'balance', 'transaction', 
            'price', 'revenue', 'cost'
        ]
        
        self.auto_approve_threshold = 0.90  # Higher threshold for finance
    
    def evaluate(self, rule_match: RuleMatch, context: Dict[str, Any]) -> Decision:
        """Evaluate rule for finance domain"""
        rule = rule_match.rule
        column = rule_match.column
        
        # Financial data - very conservative
        is_financial = any(term in column.lower() for term in self.critical_columns)
        
        if is_financial:
            # Never auto-approve imputation of financial values
            if rule.stage == 'imputation':
                return Decision(
                    rule_match=rule_match,
                    status=DecisionStatus.PENDING_REVIEW,
                    confidence=rule_match.match_score,
                    justification="Financial values require explicit approval for imputation"
                )
            
            # Outliers in financial data may be legitimate
            if rule.stage == 'outliers':
                return Decision(
                    rule_match=rule_match,
                    status=DecisionStatus.PENDING_REVIEW,
                    confidence=rule_match.match_score,
                    justification="Financial outliers may represent valid transactions - review required"
                )
        
        # High confidence non-financial
        if rule_match.match_score >= self.auto_approve_threshold:
            return Decision(
                rule_match=rule_match,
                status=DecisionStatus.AUTO_APPROVED,
                confidence=rule_match.match_score,
                justification=f"High confidence rule for non-critical column"
            )
        
        # Default to review
        return Decision(
            rule_match=rule_match,
            status=DecisionStatus.PENDING_REVIEW,
            confidence=rule_match.match_score,
            justification="Conservative approach for financial data"
        )


class GeneralDomainPolicy(DomainPolicy):
    """General-purpose policies"""
    
    def __init__(self):
        super().__init__("general")
        self.auto_approve_threshold = 0.80
    
    def evaluate(self, rule_match: RuleMatch, context: Dict[str, Any]) -> Decision:
        """Evaluate rule for general domain"""
        
        # Simple threshold-based decision
        if rule_match.match_score >= self.auto_approve_threshold:
            return Decision(
                rule_match=rule_match,
                status=DecisionStatus.AUTO_APPROVED,
                confidence=rule_match.match_score,
                justification=f"Confidence {rule_match.match_score:.2f} exceeds threshold"
            )
        elif rule_match.match_score >= 0.65:
            return Decision(
                rule_match=rule_match,
                status=DecisionStatus.FLAGGED,
                confidence=rule_match.match_score,
                justification=f"Medium confidence - review recommended"
            )
        else:
            return Decision(
                rule_match=rule_match,
                status=DecisionStatus.REJECTED,
                confidence=rule_match.match_score,
                justification=f"Low confidence - rule not suitable"
            )


class DecisionLayer:
    """
    Makes decisions about which rules to execute based on domain policies
    """
    
    def __init__(self, domain: str = "general", auto_approve: bool = False):
        """
        Initialize decision layer
        
        Args:
            domain: Domain for policy selection
            auto_approve: Whether to auto-approve all flagged rules
        """
        self.domain = domain
        self.auto_approve = auto_approve
        
        # Initialize domain policy
        self.policy = self._get_policy(domain)
        
        # Decision history
        self.decisions: List[Decision] = []
    
    def _get_policy(self, domain: str) -> DomainPolicy:
        """Get appropriate policy for domain"""
        policies = {
            'healthcare': HealthcareDomainPolicy(),
            'finance': FinanceDomainPolicy(),
            'general': GeneralDomainPolicy()
        }
        return policies.get(domain, GeneralDomainPolicy())
    
    def make_decisions(
        self,
        rule_matches: List[RuleMatch],
        context: Dict[str, Any] = None,
        alternatives_by_match: Optional[Dict[tuple, List[RuleMatch]]] = None,
    ) -> List[Decision]:
        """
        Make decisions for all matched rules
        
        Args:
            rule_matches: List of matched rules
            context: Additional context for decision making
            
        Returns:
            List of decisions
        """
        context = context or {}
        alternatives_by_match = alternatives_by_match or {}
        decisions = []
        
        for match in rule_matches:
            ctx = dict(context or {})
            dp = ctx.get("dataset_profile")
            if dp is not None and hasattr(dp, "column_profiles"):
                col_prof = dp.column_profiles.get(match.column)
                if col_prof is not None:
                    ctx["column_profile"] = col_prof.to_dict()
            else:
                ctx["column_profile"] = match.match_details

            decision = self.policy.evaluate(match, ctx)
            
            # Auto-approve if enabled
            if self.auto_approve and decision.status == DecisionStatus.FLAGGED:
                decision.status = DecisionStatus.AUTO_APPROVED
                decision.justification += " (auto-approved)"

            losers = alternatives_by_match.get((match.column, match.rule.rule_id), [])
            self._attach_glass_box_provenance(decision, match, losers)
            
            decisions.append(decision)
            self.decisions.append(decision)
        
        # Print summary
        self._print_decision_summary(decisions)
        
        return decisions

    def _attach_glass_box_provenance(
        self,
        decision: Decision,
        match: RuleMatch,
        competing_matches: List[RuleMatch],
    ) -> None:
        """Fill rule-library text, alternatives, and a single narrative for UI / audit."""
        rule = match.rule
        j = rule.justification
        decision.rule_statistical_justification = (j.statistical or "").strip()
        decision.rule_domain_justification = (j.domain or "").strip()
        decision.rule_library_confidence = float(rule.confidence_score)

        alts: List[Dict[str, Any]] = []
        for loser in competing_matches:
            alts.append(
                {
                    "rule_id": loser.rule.rule_id,
                    "action": loser.rule.action.type,
                    "stage": loser.rule.stage,
                    "priority": loser.rule.priority,
                    "rule_library_confidence": loser.rule.confidence_score,
                    "reason_not_selected": _why_rule_not_selected(match, loser),
                }
            )
        decision.alternatives_considered = alts

        lines = [
            f"**Chosen:** `{rule.rule_id}` → `{rule.action.type}` on column `{match.column}` "
            f"(stage `{rule.stage}`).",
            f"**Match score (layer 2):** {match.match_score:.3f}. "
            f"**Rule library confidence:** {decision.rule_library_confidence:.2f}.",
        ]
        if decision.rule_statistical_justification:
            lines.append(
                f"**Statistical rationale (YAML):** {decision.rule_statistical_justification}"
            )
        if decision.rule_domain_justification:
            lines.append(
                f"**Domain rationale (YAML):** {decision.rule_domain_justification}"
            )
        lines.append(f"**Policy layer ({self.domain}):** {decision.justification}")
        if alts:
            lines.append("**Competing rules (same column & stage, not executed):**")
            for a in alts:
                lines.append(
                    f"- `{a['rule_id']}` ({a['action']}, priority {a['priority']}): "
                    f"{a['reason_not_selected']}"
                )
        else:
            lines.append(
                "**Competing rules:** none — this was the only matching rule for this column/stage."
            )
        decision.why_provenance = "\n\n".join(lines)
    
    def _print_decision_summary(self, decisions: List[Decision]):
        """Print summary of decisions"""
        status_counts = {}
        for decision in decisions:
            status = decision.status.value
            status_counts[status] = status_counts.get(status, 0) + 1
        
        print(f"\n{'='*60}")
        print(f"DECISION SUMMARY")
        print(f"{'='*60}")
        print(f"Total Decisions: {len(decisions)}")
        for status, count in sorted(status_counts.items()):
            print(f"  {status}: {count}")
        print(f"{'='*60}\n")
    
    def get_approved_rules(self, decisions: List[Decision] = None) -> List[RuleMatch]:
        """
        Get all approved rules ready for execution
        
        Args:
            decisions: List of decisions (uses all decisions if None)
            
        Returns:
            List of approved rule matches
        """
        if decisions is None:
            decisions = self.decisions
        
        approved = [
            d.rule_match for d in decisions
            if d.status in [DecisionStatus.APPROVED, DecisionStatus.AUTO_APPROVED]
        ]
        
        return approved
    
    def get_pending_reviews(self, decisions: List[Decision] = None) -> List[Decision]:
        """Get all decisions pending review"""
        if decisions is None:
            decisions = self.decisions
        
        pending = [
            d for d in decisions
            if d.status in [DecisionStatus.PENDING_REVIEW, DecisionStatus.FLAGGED]
        ]
        
        return pending
    
    def override_decision(
        self,
        decision: Decision,
        new_status: DecisionStatus,
        reviewer: str,
        reason: str
    ):
        """
        Override a decision (human-in-the-loop)
        
        Args:
            decision: Decision to override
            new_status: New status
            reviewer: Name of reviewer
            reason: Reason for override
        """
        decision.status = new_status
        decision.reviewer = reviewer
        decision.override_reason = reason
        decision.timestamp = datetime.now().isoformat()
        
        print(f"✅ Decision overridden by {reviewer}: {decision.rule_match.rule.rule_id} -> {new_status.value}")


if __name__ == "__main__":
    import sys
    import numpy as np
    import pandas as pd
    from pathlib import Path
    
    sys.path.insert(0, str(Path(__file__).parent.parent))
    
    from core.profiler import DataProfiler
    from core.rule_matcher import RuleMatcher
    from governance.rule_library import RuleLibrary
    
    # Create sample data
    np.random.seed(42)
    data = pd.DataFrame({
        'patient_id': range(1, 101),
        'glucose': np.random.normal(120, 20, 100),
        'diagnosis': np.random.choice(['Diabetes', 'Healthy'], 100),
    })
    data.loc[np.random.choice(100, 30, replace=False), 'glucose'] = np.nan
    
    # Profile and match
    profiler = DataProfiler()
    profile = profiler.profile(data)
    
    library = RuleLibrary()
    matcher = RuleMatcher(library)
    matches = matcher.match_rules(profile, domain='healthcare')
    
    # Make decisions
    decision_layer = DecisionLayer(domain='healthcare', auto_approve=False)
    decisions = decision_layer.make_decisions(matches)
    
    # Show pending reviews
    pending = decision_layer.get_pending_reviews()
    print(f"\n⏳ Pending Reviews: {len(pending)}")
    for d in pending:
        print(f"  • {d.rule_match.rule.rule_id} on '{d.rule_match.column}': {d.justification}")
