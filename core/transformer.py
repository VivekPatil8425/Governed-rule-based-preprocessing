"""
Transformation Engine - Layer 4
Executes approved preprocessing rules with full provenance tracking.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime
from sklearn.preprocessing import StandardScaler, RobustScaler
from core.decision_layer import Decision, DecisionStatus


@dataclass
class TransformationRecord:
    """Record of a single transformation"""
    rule_id: str
    column: str
    action_type: str
    parameters: Dict[str, Any]
    timestamp: str
    affected_rows: int
    original_stats: Dict[str, Any]
    transformed_stats: Dict[str, Any]
    justification: str
    why_provenance: str = ""
    policy_justification: str = ""
    alternatives_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            'rule_id': self.rule_id,
            'column': self.column,
            'action_type': self.action_type,
            'parameters': self.parameters,
            'timestamp': self.timestamp,
            'affected_rows': self.affected_rows,
            'original_stats': self.original_stats,
            'transformed_stats': self.transformed_stats,
            'rule_statistical_rationale': self.justification,
            'policy_justification': self.policy_justification,
            'alternatives_summary': self.alternatives_summary,
            'why_provenance': self.why_provenance,
        }


@dataclass
class TransformationResult:
    """Result of transformation pipeline"""
    transformed_data: pd.DataFrame
    records: List[TransformationRecord]
    success_count: int = 0
    failure_count: int = 0
    errors: List[str] = field(default_factory=list)
    
    def get_audit_trail(self) -> pd.DataFrame:
        """Get audit trail as DataFrame"""
        return pd.DataFrame([r.to_dict() for r in self.records])


class TransformationEngine:
    """
    Executes preprocessing transformations with full provenance tracking.
    """
    
    def __init__(self):
        """Initialize transformation engine"""
        self.transformation_registry: Dict[str, Callable] = {
            # Imputation
            'mean_imputation': self._mean_imputation,
            'median_imputation': self._median_imputation,
            'mode_imputation': self._mode_imputation,
            'conditional_median': self._conditional_median,
            'flag_high_missing': self._flag_high_missing,
            
            # Outliers
            'cap_outliers': self._cap_outliers,
            'flag_for_review': self._flag_for_review,
            
            # Scaling
            'standard_scaling': self._standard_scaling,
            'robust_scaling': self._robust_scaling,
            'min_max_scaling': self._min_max_scaling,
            
            # Encoding
            'onehot_encoding': self._onehot_encoding,
            'label_encoding': self._label_encoding,
            'target_encoding': self._target_encoding,
        }
        
        self.records: List[TransformationRecord] = []
    
    def execute(
        self,
        data: pd.DataFrame,
        decisions: List[Decision],
        context: Dict[str, Any] = None
    ) -> TransformationResult:
        """
        Execute all approved transformations
        
        Args:
            data: Input DataFrame
            decisions: List of decisions
            context: Additional context (e.g., groupby columns, target variable)
            
        Returns:
            TransformationResult with transformed data and audit trail
        """
        context = context or {}
        transformed_data = data.copy()
        records = []
        success_count = 0
        failure_count = 0
        errors = []
        
        # Filter approved decisions
        approved = [
            d for d in decisions
            if d.status in [DecisionStatus.APPROVED, DecisionStatus.AUTO_APPROVED]
        ]
        
        print(f"\n🔧 Executing {len(approved)} transformations...")
        
        for decision in approved:
            rule = decision.rule_match.rule
            column = decision.rule_match.column
            action = rule.action
            
            try:
                # Get transformation function
                transform_func = self.transformation_registry.get(action.type)
                
                if transform_func is None:
                    errors.append(f"Unknown transformation: {action.type}")
                    failure_count += 1
                    continue
                
                # Capture original statistics
                original_stats = self._get_column_stats(transformed_data[column])
                
                # Execute transformation
                transformed_data, affected_rows = transform_func(
                    transformed_data,
                    column,
                    action.parameters,
                    action.groupby,
                    context
                )
                
                # Capture transformed statistics
                transformed_stats = self._get_column_stats(transformed_data[column])
                
                # Create record
                record = TransformationRecord(
                    rule_id=rule.rule_id,
                    column=column,
                    action_type=action.type,
                    parameters=action.parameters,
                    timestamp=datetime.now().isoformat(),
                    affected_rows=affected_rows,
                    original_stats=original_stats,
                    transformed_stats=transformed_stats,
                    justification=(rule.justification.statistical or "").strip(),
                    why_provenance=decision.why_provenance,
                    policy_justification=decision.justification,
                    alternatives_summary=decision.alternatives_summary(),
                )
                
                records.append(record)
                self.records.append(record)
                success_count += 1
                
                print(f"  ✓ {rule.rule_id}: {action.type} on '{column}' ({affected_rows} rows)")
                
            except Exception as e:
                error_msg = f"Error in {rule.rule_id} on '{column}': {str(e)}"
                errors.append(error_msg)
                failure_count += 1
                print(f"  ✗ {error_msg}")
        
        print(f"\n✅ Completed: {success_count} successful, {failure_count} failed")
        
        return TransformationResult(
            transformed_data=transformed_data,
            records=records,
            success_count=success_count,
            failure_count=failure_count,
            errors=errors
        )
    
    def _get_column_stats(self, series: pd.Series) -> Dict[str, Any]:
        """Get statistics for a column"""
        stats = {
            'count': len(series),
            'missing': series.isnull().sum(),
            'missing_rate': series.isnull().sum() / len(series)
        }
        
        if pd.api.types.is_numeric_dtype(series):
            non_null = series.dropna()
            if len(non_null) > 0:
                stats.update({
                    'mean': float(non_null.mean()),
                    'median': float(non_null.median()),
                    'std': float(non_null.std()),
                    'min': float(non_null.min()),
                    'max': float(non_null.max())
                })
        else:
            stats['unique'] = series.nunique()
            if len(series) > 0:
                stats['mode'] = series.mode()[0] if len(series.mode()) > 0 else None
        
        return stats
    
    # IMPUTATION METHODS
    
    def _mean_imputation(
        self, data: pd.DataFrame, column: str, 
        params: Dict, groupby: str, context: Dict
    ) -> tuple:
        """Impute missing values with mean"""
        missing_mask = data[column].isnull()
        affected_rows = missing_mask.sum()
        
        if affected_rows > 0:
            mean_value = data[column].mean()
            data.loc[missing_mask, column] = mean_value
        
        return data, affected_rows
    
    def _median_imputation(
        self, data: pd.DataFrame, column: str,
        params: Dict, groupby: str, context: Dict
    ) -> tuple:
        """Impute missing values with median"""
        missing_mask = data[column].isnull()
        affected_rows = missing_mask.sum()
        
        if affected_rows > 0:
            median_value = data[column].median()
            data.loc[missing_mask, column] = median_value
        
        return data, affected_rows
    
    def _mode_imputation(
        self, data: pd.DataFrame, column: str,
        params: Dict, groupby: str, context: Dict
    ) -> tuple:
        """Impute missing values with mode"""
        missing_mask = data[column].isnull()
        affected_rows = missing_mask.sum()
        
        if affected_rows > 0:
            mode_value = data[column].mode()[0] if len(data[column].mode()) > 0 else None
            if mode_value is not None:
                data.loc[missing_mask, column] = mode_value
        
        return data, affected_rows
    
    def _conditional_median(
        self, data: pd.DataFrame, column: str,
        params: Dict, groupby: str, context: Dict
    ) -> tuple:
        """Impute missing values with group-wise median"""
        missing_mask = data[column].isnull()
        affected_rows = missing_mask.sum()
        
        if affected_rows > 0:
            gb_col = groupby or (context or {}).get("groupby_column")
            if gb_col and gb_col in data.columns:
                for group_value in data[gb_col].unique():
                    group_mask = (data[gb_col] == group_value) & missing_mask
                    if group_mask.sum() > 0:
                        group_median = data.loc[data[gb_col] == group_value, column].median()
                        data.loc[group_mask, column] = group_median
            else:
                median_value = data[column].median()
                data.loc[missing_mask, column] = median_value

        return data, affected_rows
    
    def _flag_high_missing(
        self, data: pd.DataFrame, column: str,
        params: Dict, groupby: str, context: Dict
    ) -> tuple:
        """Flag columns with high missing rates"""
        # Create flag column
        flag_column = f"{column}_missing_flag"
        data[flag_column] = data[column].isnull().astype(int)
        
        return data, data[flag_column].sum()
    
    # OUTLIER METHODS
    
    def _cap_outliers(
        self, data: pd.DataFrame, column: str,
        params: Dict, groupby: str, context: Dict
    ) -> tuple:
        """Cap outliers using IQR method"""
        method = params.get('method', 'iqr')
        threshold = params.get('threshold', 1.5)
        
        if method == 'iqr':
            Q1 = data[column].quantile(0.25)
            Q3 = data[column].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            
            # Cap values
            outlier_mask = (data[column] < lower_bound) | (data[column] > upper_bound)
            affected_rows = outlier_mask.sum()
            
            data.loc[data[column] < lower_bound, column] = lower_bound
            data.loc[data[column] > upper_bound, column] = upper_bound
        
        return data, affected_rows
    
    def _flag_for_review(
        self, data: pd.DataFrame, column: str,
        params: Dict, groupby: str, context: Dict
    ) -> tuple:
        """Flag outliers for manual review"""
        Q1 = data[column].quantile(0.25)
        Q3 = data[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        flag_column = f"{column}_outlier_flag"
        outlier_mask = (data[column] < lower_bound) | (data[column] > upper_bound)
        data[flag_column] = outlier_mask.astype(int)
        
        return data, outlier_mask.sum()
    
    # SCALING METHODS
    
    def _standard_scaling(
        self, data: pd.DataFrame, column: str,
        params: Dict, groupby: str, context: Dict
    ) -> tuple:
        """Apply standard scaling (z-score normalization)"""
        non_null_mask = data[column].notnull()
        affected_rows = non_null_mask.sum()
        
        if affected_rows > 0:
            scaler = StandardScaler()
            data.loc[non_null_mask, column] = scaler.fit_transform(
                data.loc[non_null_mask, column].values.reshape(-1, 1)
            ).flatten()
        
        return data, affected_rows
    
    def _robust_scaling(
        self, data: pd.DataFrame, column: str,
        params: Dict, groupby: str, context: Dict
    ) -> tuple:
        """Apply robust scaling (median and IQR)"""
        non_null_mask = data[column].notnull()
        affected_rows = non_null_mask.sum()
        
        if affected_rows > 0:
            scaler = RobustScaler()
            data.loc[non_null_mask, column] = scaler.fit_transform(
                data.loc[non_null_mask, column].values.reshape(-1, 1)
            ).flatten()
        
        return data, affected_rows
    
    def _min_max_scaling(
        self, data: pd.DataFrame, column: str,
        params: Dict, groupby: str, context: Dict
    ) -> tuple:
        """Apply min-max scaling to [0, 1]"""
        non_null_mask = data[column].notnull()
        affected_rows = non_null_mask.sum()
        
        if affected_rows > 0:
            min_val = data.loc[non_null_mask, column].min()
            max_val = data.loc[non_null_mask, column].max()
            
            if max_val > min_val:
                data.loc[non_null_mask, column] = (
                    (data.loc[non_null_mask, column] - min_val) / (max_val - min_val)
                )
        
        return data, affected_rows
    
    # ENCODING METHODS
    
    def _onehot_encoding(
        self, data: pd.DataFrame, column: str,
        params: Dict, groupby: str, context: Dict
    ) -> tuple:
        """Apply one-hot encoding"""
        original_columns = set(data.columns)
        
        # One-hot encode
        encoded = pd.get_dummies(data[column], prefix=column, drop_first=False)
        data = pd.concat([data, encoded], axis=1)
        
        # Drop original column
        data = data.drop(columns=[column])
        
        new_columns = set(data.columns) - original_columns
        affected_rows = len(data)
        
        return data, affected_rows
    
    def _label_encoding(
        self, data: pd.DataFrame, column: str,
        params: Dict, groupby: str, context: Dict
    ) -> tuple:
        """Apply label encoding"""
        non_null_mask = data[column].notnull()
        affected_rows = non_null_mask.sum()
        
        if affected_rows > 0:
            # Create mapping
            unique_values = sorted(data[column].dropna().unique())
            mapping = {val: idx for idx, val in enumerate(unique_values)}
            
            # Apply encoding
            data.loc[non_null_mask, column] = data.loc[non_null_mask, column].map(mapping)
        
        return data, affected_rows
    
    def _target_encoding(
        self, data: pd.DataFrame, column: str,
        params: Dict, groupby: str, context: Dict
    ) -> tuple:
        """Apply target encoding (requires target variable in context)"""
        target = context.get('target_variable')
        
        if target is None or target not in data.columns:
            # Fall back to frequency encoding
            freq_map = data[column].value_counts(normalize=True).to_dict()
            data[column] = data[column].map(freq_map)
            affected_rows = len(data)
        else:
            # Target encoding
            target_mean = data.groupby(column)[target].mean().to_dict()
            data[column] = data[column].map(target_mean)
            affected_rows = len(data)
        
        return data, affected_rows


if __name__ == "__main__":
    # Test transformation engine
    np.random.seed(42)
    
    data = pd.DataFrame({
        'age': np.random.randint(20, 80, 100),
        'glucose': np.concatenate([np.random.normal(120, 20, 90), [250, 280, 300, 310, 320, 330, 340, 350, 360, 370]]),
        'diagnosis': np.random.choice(['Diabetes', 'Healthy'], 100),
    })
    
    # Introduce missing values
    data.loc[np.random.choice(100, 15, replace=False), 'glucose'] = np.nan
    
    print("Original data:")
    print(data.describe())
    print(f"Missing glucose: {data['glucose'].isnull().sum()}")
    
    # Create mock decisions
    from core.decision_layer import Decision, DecisionStatus
    from core.rule_matcher import RuleMatch
    from governance.rule_library import PreprocessingRule, RuleCondition, RuleAction, RuleJustification
    
    # Mock rule for imputation
    rule = PreprocessingRule(
        rule_id="TEST_001",
        stage="imputation",
        priority=1,
        condition=RuleCondition(column="glucose"),
        action=RuleAction(type="median_imputation"),
        justification=RuleJustification(statistical="Test"),
        confidence_score=0.9
    )
    
    match = RuleMatch(rule=rule, column="glucose", match_score=0.9, match_details={})
    decision = Decision(
        rule_match=match,
        status=DecisionStatus.APPROVED,
        confidence=0.9,
        justification="Test"
    )
    
    # Execute
    engine = TransformationEngine()
    result = engine.execute(data, [decision])
    
    print("\nTransformed data:")
    print(result.transformed_data.describe())
    print(f"Missing glucose: {result.transformed_data['glucose'].isnull().sum()}")
    
    print("\nAudit trail:")
    print(result.get_audit_trail())
