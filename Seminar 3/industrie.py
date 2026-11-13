import os
import pandas as pd

#Cerinta 1
tabel = pd.read_csv("Seminar 3/IndustriaAlimentara.csv")

activitati = tabel.columns[2:]

total_angajati = tabel[activitati].sum(axis=1)

cerinta1 = tabel[total_angajati > 0]

os.makedirs("Seminar 3/data_out", exist_ok=True)
cerinta1.to_csv("Seminar 3/data_out/Cerinta1.csv", index=False)

#Cerinta 2
procente = tabel[activitati].div(total_angajati, axis=0) * 100

procente.insert(0, "Localitate", tabel["Localitate"])
procente.insert(0, "Siruta", tabel["Siruta"])

procente.to_csv("Seminar 3/data_out/Cerinta2.csv", index=False)

#Cerinta 3
populatie = pd.read_csv("Seminar 3/PopulatieLocalitati.csv")

date = tabel.merge(populatie[["Siruta", "Judet", "Populatie"]], on="Siruta")

judete = date.groupby("Judet")[list(activitati) + ["Populatie"]].sum()

total_angajati_judet = judete[activitati].sum(axis=1)
pondere = total_angajati_judet / judete["Populatie"]

pondere = pondere.sort_values(ascending=False)
pondere.name = "Pondere"
pondere.to_csv("Seminar 3/data_out/Cerinta3.csv")

#Cerinta 4
activitate_dominanta = judete[activitati].idxmax(axis=1)

activitate_dominanta.name = "Activitate"

activitate_dominanta.to_csv("Seminar 3/data_out/Cerinta4.csv")

#Cerinta 5
coduri = pd.read_csv("Seminar 3/Coduri_Judete.csv")

date_regiuni = date.merge(coduri[["IndicativJudet", "Regiune"]], left_on="Judet", right_on="IndicativJudet")

populatie_regiune = date_regiuni.groupby("Regiune")["Populatie"].sum()

medii = pd.DataFrame()

for activitate in activitati:
    ponderat = date_regiuni[activitate] * date_regiuni["Populatie"]
    suma_ponderata = ponderat.groupby(date_regiuni["Regiune"]).sum()

    medii[activitate] = suma_ponderata / populatie_regiune

medii.round(3).to_csv("Seminar 3/data_out/Cerinta5.csv")

#Cerinta 6
total_national = judete[activitati].sum()
populatie_nationala = judete["Populatie"].sum()

pondere_activitate = judete[activitati] / total_national

pondere_populatie = judete["Populatie"] / populatie_nationala

indici = pondere_activitate.div(pondere_populatie, axis=0)

indici.round(3).to_csv("Seminar 3/data_out/Cerinta6.csv")