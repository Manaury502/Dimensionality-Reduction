# Análisis de Componentes Principales (PCA)

# Importación de las librerías necesarias
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Paso 1: Cargar el conjunto de datos
# Cargamos el conjunto de datos 'Wine.csv' y separamos las características (X) y la variable objetivo (y)
dataset = pd.read_csv('Wine.csv')
X = dataset.iloc[:, :-1].values  # Todas las columnas excepto la última son las características
y = dataset.iloc[:, -1].values   # La última columna es la variable objetivo

# Paso 2: Dividir el conjunto de datos en conjunto de entrenamiento y prueba
# Utilizamos un 80% de los datos para entrenamiento y un 20% para prueba
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# Paso 3: Escalado de características
# Se realiza el escalado para que todas las características tengan media cero y varianza unitaria
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()

# Ajustamos el escalador con los datos de entrenamiento y los transformamos
X_train = sc.fit_transform(X_train)

# Aplicamos la misma transformación a los datos de prueba
X_test = sc.transform(X_test)

# Paso 4: Aplicar PCA (Análisis de Componentes Principales)

# Aplicando PCA a todas las variables para ver dónde se encuentra la mayoría de la varianza
#from sklearn.decomposition import PCA
#pca = PCA(n_components=None)
#X_train = pca.fit_transform(X_train)
#X_test = pca.transform(X_test)
#explained_variance = pca.explained_variance_ratio_  # Para explicar la varianza del dataset en base a la varianza

# Reducimos las dimensiones de las características a 2 componentes principales para facilitar la visualización
from sklearn.decomposition import PCA
pca = PCA(n_components=2)

# Ajustamos el modelo PCA con los datos de entrenamiento y los transformamos
X_train = pca.fit_transform(X_train)

# Aplicamos la misma transformación a los datos de prueba
X_test = pca.transform(X_test)

# Paso 5: Entrenar el modelo de regresión logística con el conjunto de entrenamiento
from sklearn.linear_model import LogisticRegression
classifier = LogisticRegression(random_state=0)

# Ajustamos el modelo de regresión logística a los datos de entrenamiento
classifier.fit(X_train, y_train)

# Paso 6: Realizar predicciones y generar la matriz de confusión
from sklearn.metrics import confusion_matrix, accuracy_score
y_pred = classifier.predict(X_test)  # Realizamos predicciones sobre el conjunto de prueba

# Generamos la matriz de confusión y calculamos la precisión
cm = confusion_matrix(y_test, y_pred)
print("Matriz de Confusión:\n", cm)
accuracy = accuracy_score(y_test, y_pred)
print("Precisión:", accuracy)

# Paso 7: Visualizar los resultados para el conjunto de entrenamiento
# Creamos la malla para la visualización de la frontera de decisión
from matplotlib.colors import ListedColormap
X_set, y_set = X_train, y_train
X1, X2 = np.meshgrid(np.arange(start=X_set[:, 0].min() - 1, stop=X_set[:, 0].max() + 1, step=0.01),
                     np.arange(start=X_set[:, 1].min() - 1, stop=X_set[:, 1].max() + 1, step=0.01))

# Graficamos la frontera de decisión
plt.contourf(X1, X2, classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
             alpha=0.75, cmap=ListedColormap(('red', 'green', 'blue')))

# Ajustamos los límites para una visualización limpia
plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())

# Graficamos los puntos del conjunto de entrenamiento
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1],
                c=ListedColormap(('red', 'green', 'blue'))(i), label=j)

# Añadimos títulos y etiquetas al gráfico
plt.title('Regresión Logística (Conjunto de Entrenamiento)')
plt.xlabel('PC1')  # Primer componente principal
plt.ylabel('PC2')  # Segundo componente principal
plt.legend()
plt.show()

# Paso 8: Visualizar los resultados para el conjunto de prueba
# Creamos la malla para la visualización de la frontera de decisión
X_set, y_set = X_test, y_test
X1, X2 = np.meshgrid(np.arange(start=X_set[:, 0].min() - 1, stop=X_set[:, 0].max() + 1, step=0.01),
                     np.arange(start=X_set[:, 1].min() - 1, stop=X_set[:, 1].max() + 1, step=0.01))

# Graficamos la frontera de decisión
plt.contourf(X1, X2, classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
             alpha=0.75, cmap=ListedColormap(('red', 'green', 'blue')))

# Ajustamos los límites para una visualización limpia
plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())

# Graficamos los puntos del conjunto de prueba
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1],
                c=ListedColormap(('red', 'green', 'blue'))(i), label=j)

# Añadimos títulos y etiquetas al gráfico
plt.title('Regresión Logística (Conjunto de Prueba)')
plt.xlabel('PC1')  # Primer componente principal
plt.ylabel('PC2')  # Segundo componente principal
plt.legend()
plt.show()
