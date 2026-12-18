from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cross_decomposition import CCA
from sklearn.preprocessing import StandardScaler

folder = Path(__file__).parent
output = folder / "data_out"
output.mkdir(exist_ok=True)

#Cerinta 1
tabel = pd.read_csv(folder / "bodyfat.csv")

#Cerinta 2
coloane_x = ["Density", "BodyFat", "Age", "Weight", "Height"]
coloane_y = ["Neck", "Chest", "Abdomen", "Hip", "Thigh", "Knee", "Ankle", "Biceps", "Forearm", "Wrist"]
X = tabel[coloane_x]
Y = tabel[coloane_y]

#Cerinta 3
X_std = StandardScaler().fit_transform(X)
Y_std = StandardScaler().fit_transform(Y)

numar_componente = min(len(coloane_x), len(coloane_y))
model = CCA(n_components=numar_componente, scale=False, max_iter=10000)
U, V = model.fit_transform(X_std, Y_std)

corelatii = [np.corrcoef(U[:, i], V[:, i])[0, 1] for i in range(numar_componente)]
rezultat = pd.DataFrame({
    "pereche": [f"U{i} - V{i}" for i in range(1, numar_componente + 1)],
    "corelatie": corelatii,
    "corelatie_patrata_%": np.array(corelatii) ** 2 * 100,
})
rezultat.to_csv(output / "corelatii_canonice.csv", index=False)
print("Corelatii canonice:")
print(rezultat.round(3).to_string(index=False))

#Cerinta 4
corelatii_x = np.corrcoef(X_std.T, U.T)[:len(coloane_x), len(coloane_x):]
corelatii_y = np.corrcoef(Y_std.T, V.T)[:len(coloane_y), len(coloane_y):]
procente_x = corelatii_x ** 2 * 100
procente_y = corelatii_y ** 2 * 100

#Cerinta 5
fig, axe = plt.subplots(1, 2, figsize=(12, 5))
for i, axa in enumerate(axe):
    sns.regplot(x=U[:, i], y=V[:, i], ax=axa, scatter_kws={"alpha": 0.6})
    axa.set_title(f"Perechea {i + 1}: r = {corelatii[i]:.3f}")
    axa.set_xlabel(f"U{i + 1}")
    axa.set_ylabel(f"V{i + 1}")
fig.tight_layout()
fig.savefig(output / "scoruri_canonice.png")
plt.close(fig)

#Cerinta 6
nume_u = [f"U{i}" for i in range(1, numar_componente + 1)]
nume_v = [f"V{i}" for i in range(1, numar_componente + 1)]

scoruri_x = pd.DataFrame(U, columns=nume_u)
scoruri_y = pd.DataFrame(V, columns=nume_v)
scoruri_x.to_csv(output / "scoruri_X.csv", index_label="observatie")
scoruri_y.to_csv(output / "scoruri_Y.csv", index_label="observatie")

procente_x = pd.DataFrame(procente_x, index=coloane_x, columns=nume_u)
procente_y = pd.DataFrame(procente_y, index=coloane_y, columns=nume_v)
procente_x.to_csv(output / "procente_X.csv", index_label="variabila")
procente_y.to_csv(output / "procente_Y.csv", index_label="variabila")

print("\nRezultatele sunt in", output)
