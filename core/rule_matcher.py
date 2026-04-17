"""
Rule Matcher - Layer 2
Matches data profile to applicable rules and resolves conflicts.
"""

from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
import networkx as nx
from governance.rule_library import PreprocessingRule, RuleLibrary
from core.profiler import DatasetProfile, ColumnProfile


@dataclass
class RuleMatch:
    """A matched rule with its match score"""
    rule: PreprocessingRule
    column: str
    match_score: float
    match_details: Dict[str, Any]
    
    def __repr__(self):
        return f"RuleMatch({self.rule.rule_id}, col={self.column}, score={self.match_score:.2f})"


class RuleMatcher:
    """
    Matches dataset profiles to applicable rules.
    Handles rule dependencies and conflict resolution.
    """
    
    def __init__(self, rule_library: RuleLibrary):
        """
        Initialize rule matcher
        
        Args:
            rule_library: Rule library to match against
        """
        self.rule_library = rule_library
    
    def match_rules(
        self, 
        profile: DatasetProfile,
        stage: str = None,
        domain: str = None,
        context: Dict[str, Any] = None
    ) -> List[RuleMatch]:
        """
        Find all applicable rules for the dataset
        
        Args:
            profile: Dataset profile from profiler
            stage: Specific stage to match (None for all stages)
            domain: Domain context (e.g., 'healthcare', 'finance')
            context: Additional context for domain-specific matching
            
        Returns:
            List of matched rules with scores
        """
        matches = []
        
        # Get candidate rules
        if domain:
            candidate_rules = self.rule_library.get_rules_by_domain(domain)
        else:
            candidate_rules = list(self.rule_library.rules.values())
        
        # Filter by stage if specified
        if stage:
            candidate_rules = [r for r in candidate_rules if r.stage == stage]
        
        # Match each column against rules
        for col_name, col_profile in profile.column_profiles.items():
            col_dict = col_profile.to_dict()
            
            for rule in candidate_rules:
                if rule.status != 'active':
                    continue
                
                # Check if rule condition matches
                if rule.condition.matches(col_dict, context):
                    match_score = self._calculate_match_score(rule, col_profile, context)
                    
                    match = RuleMatch(
                        rule=rule,
                        column=col_name,
                        match_score=match_score,
                        match_details={
                            'confidence': rule.confidence_score,
                            'priority': rule.priority,
                            'stage': rule.stage
                        }
                    )
                    matches.append(match)
        
        # Sort by priority and match score
        matches.sort(key=lambda m: (m.rule.priority, -m.match_score))
        
        print(f"✅ Matched {len(matches)} rules across {len(set(m.column for m in matches))} columns")
        
        return matches
    
    def _calculate_match_score(
        self, 
        rule: PreprocessingRule, 
        profile: ColumnProfile,
        context: Dict[str, Any] = None
    ) -> float:
        """
        Calculate how well a rule matches a column profile
        
        Returns:
            Score between 0 and 1
        """
        score = rule.confidence_score  # Start with rule's base confidence
        
        # Bonus for exact matches
        condition = rule.condition
        
        # Exact column name match
        if condition.column and condition.column == profile.name:
            score += 0.1
        
        # Distribution type match
        if condition.distribution_type and condition.distribution_type == profile.distribution_type:
            score += 0.05
        
        # Domain-specific match
        if condition.domain_field and context:
            if context.get(condition.domain_field) in (condition.domain_values or []):
                score += 0.1
        
        # Cap at 1.0
        return min(score, 1.0)
    
    def resolve_conflicts(self, matches: List[RuleMatch]) -> List[RuleMatch]:
        """
        Resolve conflicting rules for the same column
        
        Args:
            matches: List of rule matches
            
        Returns:
            Filtered list with conflicts resolved
        """
        # Group by column and stage
        column_stage_groups = {}
        for match in matches:
            key = (match.column, match.rule.stage)
            if key not in column_stage_groups:
                column_stage_groups[key] = []
            column_stage_groups[key].append(match)
        
        resolved = []
        conflicts_found = 0
        
        for key, group_matches in column_stage_groups.items():
            if len(group_matches) == 1:
                resolved.append(group_matches[0])
                continue
            
            # Check for explicit conflicts
            conflict_ids = set()
            for match in group_matches:
                conflict_ids.update(match.rule.conflicts_with)
            
            # Remove conflicting rules
            non_conflicting = [
                m for m in group_matches 
                if m.rule.rule_id not in conflict_ids
            ]
            
            if len(non_conflicting) == 0:
                # All rules conflict - pick highest priority
                non_conflicting = group_matches
            
            if len(non_conflicting) > 1:
                conflicts_found += 1
            
            # Select best match (highest priority, then highest score)
            best_match = max(
                non_conflicting,
                key=lambda m: (m.rule.priority, m.match_score)
            )
            resolved.append(best_match)
        
        if conflicts_found > 0:
            print(f"⚠️  Resolved {conflicts_found} rule conflicts")
        
        return resolved
    
    def order_by_dependencies(self, matches: List[RuleMatch]) -> List[RuleMatch]:
        """
        Order rules based on dependencies using topological sort
        
        Args:
            matches: List of rule matches
            
        Returns:
            Ordered list respecting dependencies
        """
        # Build dependency graph
        graph = nx.DiGraph()
        
        # Add all rules as nodes
        for match in matches:
            graph.add_node(match.rule.rule_id, match=match)
        
        # Add edges for dependencies
        for match in matches:
            for dep_id in match.rule.dependencies:
                if dep_id in graph:
                    # Edge from dependency to dependent
                    graph.add_edge(dep_id, match.rule.rule_id)
        
        # Check for cycles
        if not nx.is_directed_acyclic_graph(graph):
            print("⚠️  Circular dependencies detected in rules!")
            cycles = list(nx.simple_cycles(graph))
            print(f"   Cycles: {cycles}")
            # Remove one edge from each cycle
            for cycle in cycles:
                graph.remove_edge(cycle[0], cycle[1])
        
        # Topological sort
        try:
            ordered_ids = list(nx.topological_sort(graph))
            
            # Map back to matches
            id_to_match = {m.rule.rule_id: m for m in matches}
            ordered_matches = [id_to_match[rid] for rid in ordered_ids if rid in id_to_match]
            stage_rank = {"outliers": 0, "imputation": 1, "scaling": 2, "encoding": 3}
            ordered_matches.sort(
                key=lambda m: (stage_rank.get(m.rule.stage, 99), -m.rule.priority, -m.match_score)
            )
            return ordered_matches
        
        except nx.NetworkXError as e:
            print(f"⚠️  Error in dependency ordering: {e}")
            return matches
    
    def get_execution_plan(
        self,
        profile: DatasetProfile,
        domain: str = None,
        context: Dict[str, Any] = None
    ) -> Dict[str, List[RuleMatch]]:
        """
        Generate complete execution plan organized by stage
        
        Args:
            profile: Dataset profile
            domain: Domain context
            context: Additional context
            
        Returns:
            Dictionary mapping stage to ordered list of rule matches
        """
        # Match all rules
        all_matches = self.match_rules(profile, domain=domain, context=context)
        
        # Resolve conflicts
        resolved_matches = self.resolve_conflicts(all_matches)
        
        # Order by dependencies
        ordered_matches = self.order_by_dependencies(resolved_matches)
        
        # Group by stage
        stage_order = ['outliers', 'imputation', 'scaling', 'encoding']
        execution_plan = {stage: [] for stage in stage_order}
        
        for match in ordered_matches:
            stage = match.rule.stage
            if stage in execution_plan:
                execution_plan[stage].append(match)
            else:
                execution_plan[stage] = [match]
        
        # Print summary
        print(f"\n{'='*60}")
        print(f"EXECUTION PLAN")
        print(f"{'='*60}")
        for stage in stage_order:
            if execution_plan[stage]:
                print(f"\n{stage.upper()} ({len(execution_plan[stage])} rules):")
                for match in execution_plan[stage]:
                    print(f"  • {match.rule.rule_id}: {match.rule.action.type} on '{match.column}'")
                    print(f"    Confidence: {match.rule.confidence_score:.2f}, Match: {match.match_score:.2f}")
        print(f"{'='*60}\n")
        
        return execution_plan


if __name__ == "__main__":
    import sys
    import numpy as np
    import pandas as pd
    from pathlib import Path
    
    # Add parent directory to path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    
    from core.profiler import DataProfiler
    from governance.rule_library import RuleLibrary
    
    # Create sample data
    np.random.seed(42)
    data = pd.DataFrame({
        'patient_id': range(1, 101),
        'age': np.random.randint(20, 80, 100),
        'glucose': np.concatenate([
            np.random.normal(120, 20, 90), 
            [250, 280, 300, 310, 320, 330, 340, 350, 360, 370]
        ]),
        'blood_pressure': np.random.normal(120, 15, 100),
        'diagnosis': np.random.choice(['Diabetes', 'Healthy', 'Pre-Diabetes'], 100),
    })
    
    # Introduce missing values
    data.loc[np.random.choice(100, 15, replace=False), 'glucose'] = np.nan
    data.loc[np.random.choice(100, 5, replace=False), 'diagnosis'] = np.nan
    
    # Profile data
    profiler = DataProfiler()
    profile = profiler.profile(data)
    
    # Load rules and match
    library = RuleLibrary()
    matcher = RuleMatcher(library)
    
    # Generate execution plan
    execution_plan = matcher.get_execution_plan(
        profile=profile,
        domain='healthcare',
        context={'diagnosis': 'Diabetes'}
    )
