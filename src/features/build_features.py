import pandas as pd

def _map_binary_series(s: pd.Series) -> pd.Series:
   
    vals = list(pd.Series(s.dropna().unique()).astype(str))
    valset = set(vals)

    if valset == {'Yes', 'No'}:
        return s.map({'Yes': 1, 'No': 0}).astype('Int64')
    
    if valset == {'Male', 'Female'}:
        return s.map({'Male': 1, 'Female': 0}).astype('Int64')
    
    if len(vals) == 2:
        sorted_values = sorted(vals)
        mapping = {sorted_values[0]: 0, sorted_values[1]: 1}
        return s.astype(str).map(mapping).astype('Int64')
    
    return s

def build_features(df: pd.DataFrame, target_col: str = 'Churn') -> pd.DataFrame:

    df = df.copy()

    print(df.shape[1])

    obj_cols = [c for c in df.select_dtypes(include=['object']).columns if c!= target_col]

    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()

    binary_cols = [c for c in obj_cols if df[c].dropna().unique().size == 2]
    multi_cols = [c for c in obj_cols if df[c].dropna().unique().size > 2]

    for c in binary_cols:
        df[c] = _map_binary_series(df[c].astype(str))

    
    bool_cols = df.select_dtypes(include=['bool']).columns.tolist()
    if bool_cols:
        df[bool_cols] = df[bool_cols].astype('Int64')
    
    if multi_cols:
        df = pd.get_dummies(df, columns=multi_cols, drop_first=True)

    
    for c in binary_cols:
        if pd.api.types.is_integer_dtype(df[c]):
            df[c] = df[c].fillna(0).astype('Int64')
    
    return df