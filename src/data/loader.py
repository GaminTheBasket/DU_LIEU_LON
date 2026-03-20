import pandas as pd

def load_data(filepath):
    """
    Tải dữ liệu từ file CSV.
    
    Tham số:
    -----------
    filepath : str
        Đường dẫn đến file CSV
        
    Trả về:
    --------
    pd.DataFrame
        Dữ liệu đã tải
    """
    return pd.read_csv(filepath)
