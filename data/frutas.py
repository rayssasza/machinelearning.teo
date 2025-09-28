#%%
import pandas as pd 

df = pd.read_excel("dados_frutas.xlsx")
df
#%%
# importa os modelos de arvore
from sklearn import tree

arvore = tree.DecisionTreeClassifier()

# %%

y = df['Fruta']

caracteristicas = ["Arredondada", "Suculenta", "Vermelha", "Doce"]
X = df[caracteristicas]

# %% Isso é a parte do machine learning
#aqui onde ele reconhece os padrões
arvore.fit(X, y)
# %% cada elemento corresponde a uma caracteristica mencionada antes de doce, vermelha, etc.
arvore.predict([[1, 1, 1, 1]])
# %%

import matplotlib.pyplot as plt 

plt.figure(dpi=400)

tree.plot_tree(arvore,
               feature_names=y.unique().sort(),
               class_names=arvore.classes_,
               filled=True)

#%%
proba = arvore.predict_proba([[1, 1, 1, 1]])[0]
pd.Series(proba, index=arvore.classes_)