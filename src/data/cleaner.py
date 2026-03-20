import pandas as pd
import numpy as np

def handle_missing(df):
    """
    Xử lý giá trị thiếu trong dataframe.
    
    Tham số:
    -----------
    df : pd.DataFrame
        Dataframe đầu vào
        
    Trả về:
    --------
    pd.DataFrame
        Dataframe đã xử lý giá trị thiếu
    """
    # Xóa các hàng có tất cả giá trị NaN
    df = df.dropna(how='all')
    
    # Điền giá trị trung vị cho cột số
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    
    # Điền giá trị mode cho cột phân loại
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'Unknown')
    
    return df

def handle_outliers(df):
    """
    Xử lý giá trị ngoại lệ trong các cột số bằng phương pháp IQR.
    
    Tham số:
    -----------
    df : pd.DataFrame
        Dataframe đầu vào
        
    Trả về:
    --------
    pd.DataFrame
        Dataframe đã xử lý giá trị ngoại lệ
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        
        # Xác định giới hạn giá trị ngoại lệ
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Cắt giá trị về giới hạn
        df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
    
    return df
