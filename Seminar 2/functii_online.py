import pandas as pd

#Cerinta 2
def nan_replace_df(tabel):
    coloane_numerice = tabel.select_dtypes(include="number").columns
    tabel[coloane_numerice] = tabel[coloane_numerice].fillna(tabel[coloane_numerice].mean())
    
    return tabel

#Bonus
def salvare_matrice(x, index_linie, index_coloana, fisier):
    matrice = pd.DataFrame(x, index=index_linie, columns=index_coloana)
    matrice.to_csv(fisier)