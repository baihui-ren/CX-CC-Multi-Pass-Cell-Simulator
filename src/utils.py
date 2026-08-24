"""Small validation and export utilities."""
import pandas as pd

def positive(value:float,name:str) -> float:
    """Validate a positive scalar with a user-facing Chinese error."""
    if value<=0: raise ValueError(f"{name} 必须大于 0。")
    return value

def spectrum_from_upload(file) -> tuple:
    """Read wavelength_nm,intensity data and normalize intensity."""
    df=pd.read_csv(file,sep=None,engine="python",comment="#")
    if not {"wavelength_nm","intensity"}.issubset(df.columns):
        raise ValueError("光谱文件必须包含 wavelength_nm 和 intensity 两列。")
    df=df[["wavelength_nm","intensity"]].dropna().sort_values("wavelength_nm")
    if len(df)<8 or df.intensity.max()<=0: raise ValueError("有效光谱数据不足或强度无效。")
    return df.wavelength_nm.to_numpy(),(df.intensity/df.intensity.max()).to_numpy()
