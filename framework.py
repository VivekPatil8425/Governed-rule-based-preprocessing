"""
Main Framework Orchestrator
Coordinates all layers of the preprocessing pipeline.
"""

import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional, List
from collections import defaultdict
from dataclasses import dataclass

from core.profiler import DataProfiler, DatasetProfile
from core.rule_matcher import RuleMatcher
from core.decision_layer import DecisionLayer, Decision
from core.transformer import TransformationEngine, TransformationResult
from core.validator import Validator, ValidationResult
from governance.rule_library import RuleLibrary, PreprocessingRule
from utils.provenance import ProvenanceTracker


@dataclass
class FrameworkResult:
    """Complete result from preprocessing framework"""
    transformed_data: pd.DataFrame
    profile: DatasetProfile
    decisions: List[Decision]
    transformation_result: TransformationResult
    validation_result: ValidationResult
    audit_trail: pd.DataFrame
    
    def save(self, output_dir: str):
        """Save all results to directory"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save transformed data
        self.transformed_data.to_csv(output_path / "transformed_data.csv", index=False)
        
        # Save audit trail
        self.audit_trail.to_csv(output_path / "audit_trail.csv", index=False)
        
        # Save decisions
        decisions_df = pd.DataFrame([d.to_dict() for d in self.decisions])
        decisions_df.to_csv(output_path / "decisions.csv", index=False)
        
        # Save validation report
        with open(output_path / "validation_report.txt", 'w') as f:
            f.write(f"Validation Status: {'PASSED' if self.validation_result.passed else 'FAILED'}\n")
            f.write(f"Total Issues: {len(self.validation_result.issues)}\n")
            f.write(f"Critical: {self.validation_result.summary.get('critical', 0)}\n")
            f.write(f"Warnings: {self.validation_result.summary.get('warning', 0)}\n")
            f.write(f"Info: {self.validation_result.summary.get('info', 0)}\n\n")
            
            for issue in self.validation_result.issues:
                f.write(f"{issue}\n")
        
        print(f"✅ Results saved to {output_path}")


class PreprocessingFramework:
    """
    Main framework orchestrator for governed data preprocessing.
    """
    
    def __init__(
        self,
        rule_library_path: str = None,
        rule_files: List[str] = None,
        domain: str = "general",
        auto_approve: bool = False,
        confidence_threshold: float = 0.7
    ):
        """
        Initialize preprocessing framework
        
        Args:
            rule_library_path: Path to rule library directory
            rule_files: Optional list of rule YAML filenames to load from library path
            domain: Domain context ('healthcare', 'finance', 'general')
            auto_approve: Whether to auto-approve flagged rules
            confidence_threshold: Minimum confidence for auto-approval
        """
        self.domain = domain
        self.auto_approve = auto_approve
        self.confidence_threshold = confidence_threshold
        
        # Initialize components
        print(f"🚀 Initializing Preprocessing Framework")
        print(f"   Domain: {domain}")
        print(f"   Auto-approve: {auto_approve}")
        print(f"   Confidence threshold: {confidence_threshold}")
        
        self.rule_library = RuleLibrary(rule_library_path, rule_files=rule_files)
        self.profiler = DataProfiler()
        self.matcher = RuleMatcher(self.rule_library)
        self.decision_layer = DecisionLayer(domain=domain, auto_approve=auto_approve)
        self.transformer = TransformationEngine()
        self.validator = Validator(domain=domain)
        self.provenance = ProvenanceTracker()
        
        print(f"✅ Framework initialized\n")
    
    def process(
        self,
        data: pd.DataFrame,
        context: Dict[str, Any] = None,
        validate_output: bool = True,
        columns: List[str] = None
    ) -> FrameworkResult:
        """
        Execute complete preprocessing pipeline
        
        Args:
            data: Input DataFrame
            context: Additional context (e.g., groupby columns, target variable)
            validate_output: Whether to validate transformed data
            columns: Specific columns to process (None for all)
            
        Returns:
            FrameworkResult with all outputs and audit trail
        """
        context = context or {}
        
        print(f"\n{'='*70}")
        print(f"PREPROCESSING PIPELINE EXECUTION")
        print(f"{'='*70}\n")
        
        # Track provenance
        self.provenance.start_pipeline(data)
        
        # LAYER 1: PROFILE DATA
        print(f"📊 LAYER 1: DATA PROFILING")
        print(f"{'-'*70}")
        profile = self.profiler.profile(data)
        self.provenance.add_stage("profiling", profile.to_dict())
        
        # LAYER 2: MATCH RULES
        print(f"\n🔍 LAYER 2: RULE MATCHING")
        print(f"{'-'*70}")
        matches = self.matcher.match_rules(
            profile=profile,
            domain=self.domain,
            context=context
        )
        
        if columns:
            # Filter matches to specified columns
            matches = [m for m in matches if m.column in columns]

        by_column_stage: Dict[tuple, list] = defaultdict(list)
        for m in matches:
            by_column_stage[(m.column, m.rule.stage)].append(m)

        resolved_matches = self.matcher.resolve_conflicts(matches)
        ordered_matches = self.matcher.order_by_dependencies(resolved_matches)

        alternatives_by_match: Dict[tuple, list] = {}
        for m in ordered_matches:
            key = (m.column, m.rule.stage)
            siblings = by_column_stage[key]
            alternatives_by_match[(m.column, m.rule.rule_id)] = [
                x for x in siblings if x.rule.rule_id != m.rule.rule_id
            ]
        self.provenance.add_stage("rule_matching", {
            'total_matches': len(matches),
            'after_resolution': len(resolved_matches),
            'final_ordered': len(ordered_matches)
        })
        
        # LAYER 3: MAKE DECISIONS
        print(f"\n⚖️  LAYER 3: DECISION MAKING")
        print(f"{'-'*70}")
        decision_context = dict(context)
        decision_context["dataset_profile"] = profile
        decisions = self.decision_layer.make_decisions(
            rule_matches=ordered_matches,
            context=decision_context,
            alternatives_by_match=alternatives_by_match,
        )
        self.provenance.add_stage("decisions", {
            'total_decisions': len(decisions),
            'approved': len([d for d in decisions if d.status.value in ['approved', 'auto_approved']]),
            'pending': len([d for d in decisions if d.status.value in ['pending_review', 'flagged']]),
            'rejected': len([d for d in decisions if d.status.value == 'rejected'])
        })
        
        # Check for pending reviews
        pending = self.decision_layer.get_pending_reviews(decisions)
        if pending and not self.auto_approve:
            print(f"\n⏳ {len(pending)} decisions pending manual review:")
            for d in pending:
                print(f"   • {d.rule_match.rule.rule_id} on '{d.rule_match.column}'")
                print(f"     Reason: {d.justification}")
            print(f"\n   Set auto_approve=True to proceed automatically")
        
        # LAYER 4: EXECUTE TRANSFORMATIONS
        print(f"\n🔧 LAYER 4: TRANSFORMATION EXECUTION")
        print(f"{'-'*70}")
        transformation_result = self.transformer.execute(
            data=data,
            decisions=decisions,
            context=context
        )
        self.provenance.add_stage("transformation", {
            'success_count': transformation_result.success_count,
            'failure_count': transformation_result.failure_count,
            'errors': transformation_result.errors
        })
        
        # LAYER 5: VALIDATE OUTPUT
        validation_result = None
        if validate_output:
            print(f"\n✓ LAYER 5: OUTPUT VALIDATION")
            print(f"{'-'*70}")
            val_columns = columns
            if columns is not None:
                td_cols = transformation_result.transformed_data.columns
                existing = [c for c in columns if c in td_cols]
                val_columns = existing if existing else None
            validation_result = self.validator.validate(
                transformed_data=transformation_result.transformed_data,
                original_data=data,
                columns=val_columns
            )
            self.provenance.add_stage("validation", {
                'passed': validation_result.passed,
                'critical_issues': validation_result.summary.get('critical', 0),
                'warnings': validation_result.summary.get('warning', 0)
            })
        
        # Generate audit trail
        audit_trail = transformation_result.get_audit_trail()
        self.provenance.finalize(transformation_result.transformed_data)
        
        # Create result
        result = FrameworkResult(
            transformed_data=transformation_result.transformed_data,
            profile=profile,
            decisions=decisions,
            transformation_result=transformation_result,
            validation_result=validation_result,
            audit_trail=audit_trail
        )
        
        print(f"\n{'='*70}")
        print(f"PIPELINE COMPLETE")
        print(f"{'='*70}")
        print(f"✅ Transformations: {transformation_result.success_count} successful")
        if validation_result:
            print(f"✅ Validation: {'PASSED' if validation_result.passed else 'FAILED'}")
        print(f"{'='*70}\n")
        
        return result
    
    def add_rule(self, rule: PreprocessingRule):
        """Add custom rule to library"""
        self.rule_library.add_rule(rule)
    
    def get_rule(self, rule_id: str) -> Optional[PreprocessingRule]:
        """Get rule by ID"""
        return self.rule_library.get_rule(rule_id)
    
    def list_rules(self, stage: str = None) -> List[PreprocessingRule]:
        """List all rules (optionally filtered by stage)"""
        if stage:
            return self.rule_library.get_rules_by_stage(stage)
        return list(self.rule_library.rules.values())


if __name__ == "__main__":
    import numpy as np
    
    # Create sample healthcare dataset
    np.random.seed(42)
    
    data = pd.DataFrame({
        'patient_id': range(1, 201),
        'age': np.random.randint(20, 80, 200),
        'glucose': np.concatenate([
            np.random.normal(120, 20, 180),
            [250, 280, 300, 310, 320, 330, 340, 350, 360, 370, 380, 390, 400, 410, 420, 430, 440, 450, 460, 470]
        ]),
        'blood_pressure': np.random.normal(120, 15, 200),
        'bmi': np.random.normal(25, 5, 200),
        'diagnosis': np.random.choice(['Diabetes', 'Healthy', 'Pre-Diabetes'], 200, p=[0.3, 0.5, 0.2]),
        'smoker': np.random.choice(['Yes', 'No'], 200, p=[0.3, 0.7])
    })
    
    # Introduce missing values
    data.loc[np.random.choice(200, 30, replace=False), 'glucose'] = np.nan
    data.loc[np.random.choice(200, 15, replace=False), 'blood_pressure'] = np.nan
    data.loc[np.random.choice(200, 10, replace=False), 'diagnosis'] = np.nan
    
    print("Original Dataset:")
    print(data.info())
    print(f"\nMissing values:")
    print(data.isnull().sum())
    
    # Initialize framework
    framework = PreprocessingFramework(
        domain='healthcare',
        auto_approve=True,  # Auto-approve for demo
        confidence_threshold=0.75
    )
    
    # Process data
    result = framework.process(
        data=data,
        context={'groupby_column': 'diagnosis'},
        validate_output=True
    )
    
    # Display results
    print("\nTransformed Dataset:")
    print(result.transformed_data.info())
    print(f"\nMissing values after processing:")
    print(result.transformed_data.isnull().sum())
    
    print("\n📋 Audit Trail:")
    print(result.audit_trail)
    
    # Save results
    result.save("output/preprocessing_results")
