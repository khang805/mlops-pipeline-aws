import pytest
from ingestion.ingestion import DataIngestor

def test_schema_changes():
    # Initialize ingestor
    ingestor = DataIngestor()
    
    # 1. First batch: initialize schema
    schema_1 = {"feature_0", "feature_1", "label"}
    ingestor.detect_schema_changes(schema_1)
    assert ingestor.schema_initialized is True
    assert ingestor.schema_changed is False
    assert ingestor.previous_schema == schema_1
    
    # 2. Second batch: unchanged schema
    ingestor.detect_schema_changes(schema_1)
    assert ingestor.schema_changed is False
    
    # 3. Third batch: feature added
    schema_2 = {"feature_0", "feature_1", "feature_2", "label"}
    ingestor.detect_schema_changes(schema_2)
    assert ingestor.schema_changed is True
    assert ingestor.previous_schema == schema_2
    
    # 4. Fourth batch: feature removed
    schema_3 = {"feature_0", "label"}
    ingestor.detect_schema_changes(schema_3)
    assert ingestor.schema_changed is True
    assert ingestor.previous_schema == schema_3
