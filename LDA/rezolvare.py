from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

folder = Path(__file__).parent
output = folder / "data_out"
output.mkdir(exist_ok=True)

tabel = pd.read_csv(folder / "hernia.csv", index_col="No.")
X = tabel.drop(columns="class")
y = tabel["class"]

y.value_counts().rename_axis("class").reset_index(name="count").to_csv(
    output / "clase_count.csv", index=False
)
tabel.groupby("class")[X.columns].mean().to_csv(output / "medii_predictori_pe_clasa.csv")

sns.boxplot(data=tabel, x="class", y="degree_spondylolisthesis")
plt.tight_layout()
plt.savefig(output / "degree_spondylolisthesis.png")
plt.close()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

model = LinearDiscriminantAnalysis()
model.fit(X_train, y_train)
print("Clase:", model.classes_)
print("Probabilitati a priori:", model.priors_)

predictii = model.predict(X_test)
pd.DataFrame({"clasa_reala": y_test, "clasa_prezisa": predictii}).to_csv(
    output / "Predictii_test.csv", index_label="No."
)

acuratete = accuracy_score(y_test, predictii)
pd.DataFrame({"acuratete": [acuratete]}).to_csv(output / "Acuratete_lda.csv", index=False)
print("Acuratete:", acuratete)

matrice = confusion_matrix(y_test, predictii, labels=model.classes_)
pd.DataFrame(matrice, index=model.classes_, columns=model.classes_).rename_axis(
    "clasa_reala"
).to_csv(output / "CM_lda.csv")

z = pd.DataFrame(model.transform(X_train), index=X_train.index, columns=["Z1", "Z2"])
z.to_csv(output / "z.csv", index_label="No.")

scoruri = z.copy()
scoruri["class"] = y_train
sns.scatterplot(data=scoruri, x="Z1", y="Z2", hue="class")
centre = scoruri.groupby("class")[["Z1", "Z2"]].mean()
plt.scatter(centre["Z1"], centre["Z2"], marker="X", s=180, c="black", label="Centre")
plt.legend()
plt.tight_layout()
plt.savefig(output / "scoruri_lda.png")
plt.close()

fig, axe = plt.subplots(2, 3, figsize=(15, 8))
for coloana, axa in zip(X.columns, axe.flat):
    sns.boxplot(data=tabel, x="class", y=coloana, ax=axa)
    axa.tick_params(axis="x", labelrotation=15)
fig.tight_layout()
fig.savefig(output / "distributii_predictori.png")
plt.close(fig)
