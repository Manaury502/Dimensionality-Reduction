# Importación de las librerías necesarias
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Paso 1: Cargar el conjunto de datos
# Importando el conjunto de datos de 'Wine.csv'
dataset = pd.read_csv('Wine.csv')

# Separando las características (X) y la variable objetivo (y)
X = dataset.iloc[:, :-1].values  # Todas las columnas excepto la última son las características
y = dataset.iloc[:, -1].values   # La última columna es la variable objetivo

# Paso 2: Dividir el conjunto de datos en conjunto de Entrenamiento y Prueba
# Usamos el 80% de los datos para entrenamiento y el 20% para prueba
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# Paso 3: Escalado de las características
# Se realiza el escalado para que las características tengan media cero y varianza unitaria (importante para LDA)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()

# Ajustamos el escalador con los datos de entrenamiento y los transformamos
X_train = scaler.fit_transform(X_train)

# Aplicamos la misma transformación a los datos de prueba (importante para evitar filtración de datos)
X_test = scaler.transform(X_test)

# Paso 4: Aplicar Análisis Discriminante Lineal (LDA) para reducción de dimensionalidad
# Reducimos los datos a 2 componentes para poder visualizarlos de forma efectiva
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
lda = LDA(n_components=2)

# Ajustamos el modelo LDA a los datos de entrenamiento y los transformamos
X_train = lda.fit_transform(X_train, y_train)

# Aplicamos la misma transformación a los datos de prueba
X_test = lda.transform(X_test)

# Paso 5: Entrenar el modelo de Regresión Logística
# Usamos la regresión logística como clasificador después de la reducción de dimensionalidad con LDA
from sklearn.linear_model import LogisticRegression
classifier = LogisticRegression(random_state=0)

# Ajustamos el modelo de regresión logística a los datos de entrenamiento
classifier.fit(X_train, y_train)

# Paso 6: Evaluar el modelo usando la Matriz de Confusión y la Precisión
from sklearn.metrics import confusion_matrix, accuracy_score

# Realizamos predicciones sobre el conjunto de prueba
y_pred = classifier.predict(X_test)

# Generamos la matriz de confusión y calculamos la precisión
cm = confusion_matrix(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)

# Mostramos la matriz de confusión y la precisión
print("Matriz de Confusión:\n", cm)
print("Puntuación de Precisión:", accuracy)

# Paso 7: Visualizar los resultados
# Visualizamos los resultados para el conjunto de entrenamiento

# Creamos una malla para graficar la frontera de decisión
from matplotlib.colors import ListedColormap
X_set, y_set = X_train, y_train

# Generamos la malla para la visualización de la frontera de decisión
X1, X2 = np.meshgrid(np.arange(start=X_set[:, 0].min() - 1, stop=X_set[:, 0].max() + 1, step=0.01),
                     np.arange(start=X_set[:, 1].min() - 1, stop=X_set[:, 1].max() + 1, step=0.01))

# Graficamos la frontera de decisión
plt.contourf(X1, X2, classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
             alpha=0.75, cmap=ListedColormap(('red', 'green', 'blue')))

# Ajustamos los límites para una visualización limpia
plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())

# Graficamos los datos de entrenamiento
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1],
                c=ListedColormap(('red', 'green', 'blue'))(i), label=j)

# Añadimos etiquetas y leyenda al gráfico
plt.title('Regresión Logística (Conjunto de Entrenamiento)')
plt.xlabel('LD1')  # Primer componente de LDA
plt.ylabel('LD2')  # Segundo componente de LDA
plt.legend()
plt.show()

# Visualizamos los resultados para el conjunto de prueba
X_set, y_set = X_test, y_test

# Generamos la malla para la visualización de la frontera de decisión
X1, X2 = np.meshgrid(np.arange(start=X_set[:, 0].min() - 1, stop=X_set[:, 0].max() + 1, step=0.01),
                     np.arange(start=X_set[:, 1].min() - 1, stop=X_set[:, 1].max() + 1, step=0.01))

# Graficamos la frontera de decisión
plt.contourf(X1, X2, classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
             alpha=0.75, cmap=ListedColormap(('red', 'green', 'blue')))

# Ajustamos los límites para una visualización limpia
plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())

# Graficamos los datos de prueba
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1],
                c=ListedColormap(('red', 'green', 'blue'))(i), label=j)

# Añadimos etiquetas y leyenda al gráfico
plt.title('Regresión Logística (Conjunto de Prueba)')
plt.xlabel('LD1')  # Primer componente de LDA
plt.ylabel('LD2')  # Segundo componente de LDA
plt.legend()
plt.show()
