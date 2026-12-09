"""xlsx (two header rows: feature name merged over ch0..ch7) -> data/gps3d.parquet with columns 'feature|chN'."""
import openpyxl, pandas as pd
wb = openpyxl.load_workbook("data/GPS_Dataset_3D_8_Channels_Authentic_and_Simulated.xlsx", read_only=True)
rows = wb.active.iter_rows(values_only=True)
h1, h2 = next(rows), next(rows)
names, cur = [], None
for a, b in zip(h1, h2):
    cur = a if a is not None else cur
    names.append(f"{cur}|{b}")
pd.DataFrame(list(rows), columns=names).to_parquet("data/gps3d.parquet")
