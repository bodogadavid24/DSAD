import pandas as pd
import os
from scipy.spatial.distance import cdist
from functii_online import salvare_matrice
from functii_online import nan_replace_df

#Cerinta 1
tabel = pd.read_csv("Seminar 2/winequality-red.csv", sep=";")

print("Dimensiunea tabelului:", tabel.shape)

print("\nPrimele 5 rânduri:")
print(tabel.head())

print("\nTipurile coloanelor:")
print(tabel.dtypes)

#Cerinta 2
print("\nValori lipsă pe fiecare coloană:")
print(tabel.isna().sum())

#Cerinta 3
vinuri_bune = tabel[tabel["quality"] >= 7]
os.makedirs("Seminar 2/data_out", exist_ok=True)
vinuri_bune.to_csv("Seminar 2/data_out/vinuri_calitate_min7.csv", index=False)

#Cerinta 4
vinuri_sortate = tabel.sort_values("alcohol", ascending=False)
top50 = vinuri_sortate.head(50)
top50.to_csv("Seminar 2/data_out/top50_alcool.csv", index=False)

#Cerinta 5
medii = tabel.groupby("quality")[["alcohol", "pH"]].mean()
medii.to_csv("Seminar 2/data_out/medii_pe_calitate.csv")

#Cerinta 6
tabel["aciditate_totala"] = (tabel["fixed acidity"] + tabel["volatile acidity"] + tabel["citric acid"])
rezultat = tabel[["quality", "alcohol", "aciditate_totala", "pH"]]
rezultat.to_csv("Seminar 2/data_out/vinuri_cu_aciditate.csv", index=False)

#Cerinta 7
medii_alcool = tabel.groupby("quality")["alcohol"].mean()
calitate_max = medii_alcool.idxmax()
rezultat = pd.DataFrame({"quality": [calitate_max]})
rezultat.to_csv("Seminar 2/data_out/calitate_max_alcool.csv", index=False)

#Cerinta 8
coloane = ["fixed acidity", "volatile acidity", "citric acid", "alcohol", "quality"]
R = tabel[coloane].corr()
R.to_csv("Seminar 2/data_out/R.csv")

#Cerinta 9
media = tabel["alcohol"].mean()
deviatia = tabel["alcohol"].std(ddof=0) #deviația standard a populației
tabel["alcohol_std"] = (tabel["alcohol"] - media) / deviatia
tabel[["alcohol", "alcohol_std"]].to_csv("Seminar 2/data_out/alcohol_standardizat.csv", index=False)

#Cerinta 10 + Bonus
coloane = ["fixed acidity", "volatile acidity", "alcohol"]
vinuri = tabel[coloane].head(20)

vinuri_std = (vinuri - vinuri.mean()) / vinuri.std(ddof=0)

distante = cdist(vinuri_std, vinuri_std, metric="euclidean")

salvare_matrice(distante, vinuri.index, vinuri.index, "Seminar 2/data_out/d_euclid_20.csv")