import pandas as pd
from src.model_training import train_model
from sklearn.ensemble import RandomForestClassifier

def test_train_model_returns_model_and_accuracy():
    X = pd.DataFrame({
        "a": [1,2,3,4],
        "b": [4,3,2,1]
    })
    y = pd.Series([0,1,0,1])
    model, acc = train_model(X, y)
    assert isinstance(model, RandomForestClassifier)
    assert 0 <= acc <= 1
