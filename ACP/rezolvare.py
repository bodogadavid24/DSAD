import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from functii import acp

url = "https://archive.ics.uci.edu/static/public/292/data.csv"
tabel = pd.read_csv(url)

coloane = [
    "Fresh",
    "Milk",
    "Grocery",
    "Frozen",
    "Detergents_Paper",
    "Delicassen"
]

date = tabel[coloane]

date_standardizate, corelatii, valori_proprii, vectori_proprii = acp(
    date.values
)

matrice_corelatii = pd.DataFrame(
    corelatii,
    index=coloane,
    columns=coloane
)

sns.heatmap(matrice_corelatii, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Matricea de corelație")
plt.tight_layout()
plt.show()

procente = valori_proprii / valori_proprii.sum() * 100
procente_cumulate = np.cumsum(procente)

print("Variația explicată de fiecare componentă:")
for i in range(len(procente)):
    print(
        f"Componenta {i + 1}: {procente[i]:.2f}% "
        f"(cumulat: {procente_cumulate[i]:.2f}%)"
    )

numar_componente = np.searchsorted(procente_cumulate, 80) + 1
print("\nNumărul de componente necesare:", numar_componente)
