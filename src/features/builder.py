import pandas as pd
from sklearn.preprocessing import LabelEncoder

def discretize_lead_time(df):
    """
    Phân loại lead_time thành các nhóm.
    
    Tham số:
    -----------
    df : pd.DataFrame
        Dataframe đầu vào có cột lead_time
        
    Trả về:
    --------
    pd.DataFrame
        Dataframe với lead_time đã phân loại
    """
    if 'lead_time' in df.columns:
        df['lead_time_category'] = pd.cut(df['lead_time'], 
                                          bins=[0, 7, 30, 90, 365, float('inf')],
                                          labels=['immediate', 'short', 'medium', 'long', 'very_long'])
    return df

def add_season_feature(df, date_col='arrival_date'):
    """
    Thêm đặc trưng mùa dựa trên tháng ngày đến.
    
    Tham số:
    -----------
    df : pd.DataFrame
        Dataframe đầu vào có cột ngày
    date_col : str
        Tên cột ngày
        
    Trả về:
    --------
    pd.DataFrame
        Dataframe với đặc trưng mùa đã thêm
    """
    df = df.copy()
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        df['month'] = df[date_col].dt.month
        df['season'] = df['month'].apply(lambda x: 
            'high_season' if x in [6, 7, 8] else  # Tháng mùa hè
            'shoulder_season' if x in [5, 9, 10] else  # Tháng mùa xuân/thu
            'low_season'  # Tháng mùa đông
        )
    return df

def encode_features(df):
    """
    Mã hóa đặc trưng phân loại bằng LabelEncoder.
    
    Tham số:
    -----------
    df : pd.DataFrame
        Dataframe đầu vào
        
    Trả về:
    --------
    pd.DataFrame
        Dataframe với đặc trưng phân loại đã mã hóa
    """
    categorical_cols = df.select_dtypes(include=['object']).columns
    
    df_encoded = df.copy()
    
    for col in categorical_cols:
        # Bỏ qua nếu cột đã là số hoặc có quá nhiều danh mục
        if col not in df_encoded.columns:
            continue
            
        le = LabelEncoder()
        df_encoded[col + '_encoded'] = le.fit_transform(df_encoded[col].astype(str))
    
    return df_encoded
    """
    Encode categorical features using LabelEncoder.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
        
    Returns:
    --------
    pd.DataFrame
        Dataframe with encoded categorical features
    """
    categorical_cols = df.select_dtypes(include=['object']).columns
    
    df_encoded = df.copy()
    
    for col in categorical_cols:
        # Skip if column is already numeric or has too many categories
        if col not in df_encoded.columns:
            continue
            
        le = LabelEncoder()
        df_encoded[col + '_encoded'] = le.fit_transform(df_encoded[col].astype(str))
    
    return df_encoded
