"""
Provenance Tracker - Utils
Tracks the history and metadata of data processing operations.
"""

import pandas as pd
import numpy as np
import json
import hashlib
import time
from datetime import datetime
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field


@dataclass
class StageMetadata:
    """Metadata for a single pipeline stage"""
    stage_name: str
    timestamp: str
    duration: float
    details: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'stage': self.stage_name,
            'timestamp': self.timestamp,
            'duration_seconds': self.duration,
            'details': self.details
        }


class ProvenanceTracker:
    """
    Tracks and maintains a full audit trail of data operations.
    Generates unique fingerprints for data and operations.
    """
    
    def __init__(self):
        """Initialize provenance tracker"""
        self.pipeline_id = f"PIPE_{int(time.time())}"
        self.stages: List[StageMetadata] = []
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        
        # Dataset fingerprints
        self.original_fingerprint: str = ""
        self.final_fingerprint: str = ""
        
        # Original dataset info
        self.original_shape: tuple = (0, 0)
        self.original_columns: List[str] = []
        
        # Transformed dataset info
        self.final_shape: tuple = (0, 0)
        self.final_columns: List[str] = []
        
        print(f"🕵️  Provenance Tracker initialized (Pipeline ID: {self.pipeline_id})")
    
    def start_pipeline(self, data: pd.DataFrame):
        """Start tracking a new pipeline execution"""
        self.start_time = time.time()
        self.original_shape = data.shape
        self.original_columns = list(data.columns)
        self.original_fingerprint = self._generate_fingerprint(data)
        
        print(f"🕵️  Tracking started: {data.shape[0]} rows × {data.shape[1]} columns")
        print(f"🕵️  Original Fingerprint: {self.original_fingerprint[:8]}...")
    
    def add_stage(self, stage_name: str, details: Dict[str, Any]):
        """Add metadata for a completed stage"""
        timestamp = datetime.now().isoformat()
        
        # Calculate duration
        prev_time = self.stages[-1].timestamp if self.stages else self.start_time
        if isinstance(prev_time, str):
            prev_time = datetime.fromisoformat(prev_time).timestamp()
        
        duration = time.time() - (prev_time if self.stages else self.start_time)
        
        metadata = StageMetadata(
            stage_name=stage_name,
            timestamp=timestamp,
            duration=duration,
            details=details
        )
        
        self.stages.append(metadata)
        print(f"🕵️  Stage '{stage_name}' completed in {duration:.3f}s")
    
    def finalize(self, data: pd.DataFrame):
        """Finalize pipeline execution and capture final state"""
        self.end_time = time.time()
        self.final_shape = data.shape
        self.final_columns = list(data.columns)
        self.final_fingerprint = self._generate_fingerprint(data)
        
        total_duration = self.end_time - self.start_time
        
        print(f"🕵️  Pipeline finalized in {total_duration:.2f}s")
        print(f"🕵️  Final Fingerprint: {self.final_fingerprint[:8]}...")
    
    def _generate_fingerprint(self, data: pd.DataFrame) -> str:
        """Generate a unique fingerprint (MD5 hash) for a DataFrame"""
        # Take a sample for performance with very large datasets
        if len(data) > 10000:
            sample = data.sample(10000, random_state=42)
        else:
            sample = data
            
        # Serialize important data characteristics
        info = {
            'shape': [int(s) for s in data.shape],
            'columns': list(data.columns),
            'dtypes': {str(k): str(v) for k, v in data.dtypes.items()},
            'sample_values': [[str(v) for v in row] for row in sample.iloc[:10, :10].values.tolist()],
            'missing_sum': int(data.isnull().sum().sum()),
            'sum': float(data.select_dtypes(include=[np.number]).sum().sum())
        }
        
        serialized = json.dumps(info, sort_keys=True)
        return hashlib.md5(serialized.encode()).hexdigest()
    
    def get_audit_report(self) -> Dict[str, Any]:
        """Generate complete audit report"""
        return {
            'pipeline_id': self.pipeline_id,
            'original_state': {
                'shape': self.original_shape,
                'columns': self.original_columns,
                'fingerprint': self.original_fingerprint
            },
            'final_state': {
                'shape': self.final_shape,
                'columns': self.final_columns,
                'fingerprint': self.final_fingerprint
            },
            'execution': {
                'start_time': datetime.fromtimestamp(self.start_time).isoformat(),
                'end_time': datetime.fromtimestamp(self.end_time).isoformat(),
                'total_duration_seconds': self.end_time - self.start_time,
                'stages': [s.to_dict() for s in self.stages]
            }
        }
    
    def save_audit_report(self, file_path: str):
        """Save audit report to JSON file"""
        report = self.get_audit_report()
        with open(file_path, 'w') as f:
            json.dump(report, f, indent=4)
        print(f"🕵️  Audit report saved to {file_path}")


if __name__ == "__main__":
    # Test provenance tracker
    tracker = ProvenanceTracker()
    
    data = pd.DataFrame({
        'a': [1, 2, 3],
        'b': ['x', 'y', 'z']
    })
    
    tracker.start_pipeline(data)
    time.sleep(0.5)
    tracker.add_stage("cleaning", {'affected_rows': 0})
    time.sleep(0.5)
    
    transformed_data = data.copy()
    transformed_data['c'] = [10, 20, 30]
    
    tracker.finalize(transformed_data)
    
    report = tracker.get_audit_report()
    print(json.dumps(report, indent=2))
