# Kernel PCA

# Importing the libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Importing the dataset
dataset = pd.read_csv('Wine.csv')  # Cargar el conjunto de datos Wine.csv
X = dataset.iloc[:, :-1].values  # Características (todas las columnas menos la última)
y = dataset.iloc[:, -1].values   # Etiquetas (última columna)

# Splitting the dataset into the Training set and Test set
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)  # 80% entrenamiento, 20% prueba

# Feature Scaling
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()  # Inicializar el escalador
X_train = sc.fit_transform(X_train)  # Ajustar y transformar el conjunto de entrenamiento
X_test = sc.transform(X_test)  # Solo transformar el conjunto de prueba

# Applying Kernel PCA (Reducción de dimensionalidad con Kernel PCA)
from sklearn.decomposition import KernelPCA
kpca = KernelPCA(n_components=2, kernel='rbf')  # Se elige un kernel RBF y 2 componentes principales
X_train = kpca.fit_transform(X_train)  # Transformar el conjunto de entrenamiento
X_test = kpca.transform(X_test)  # Transformar el conjunto de prueba

# Training the Logistic Regression model on the Training set
from sklearn.linear_model import LogisticRegression
classifier = LogisticRegression(random_state=0)  # Inicializar el clasificador de regresión logística
classifier.fit(X_train, y_train)  # Entrenar el clasificador

# Making the Confusion Matrix (Crear la matriz de confusión)
from sklearn.metrics import confusion_matrix, accuracy_score
y_pred = classifier.predict(X_test)  # Predecir las etiquetas para el conjunto de prueba
cm = confusion_matrix(y_test, y_pred)  # Calcular la matriz de confusión
print("Confusion Matrix:")
print(cm)  # Mostrar la matriz de confusión
accuracy = accuracy_score(y_test, y_pred)  # Calcular la exactitud
print(f"Accuracy: {accuracy * 100:.2f}%")  # Mostrar la exactitud en porcentaje

# Visualising the Training set results (Visualización de los resultados del conjunto de entrenamiento)
from matplotlib.colors import ListedColormap
X_set, y_set = X_train, y_train  # Establecer las variables para el conjunto de entrenamiento
X1, X2 = np.meshgrid(np.arange(start=X_set[:, 0].min() - 1, stop=X_set[:, 0].max() + 1, step=0.01),
                     np.arange(start=X_set[:, 1].min() - 1, stop=X_set[:, 1].max() + 1, step=0.01))  # Crear el grid para la visualización
plt.contourf(X1, X2, classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
             alpha=0.75, cmap=ListedColormap(('red', 'green', 'blue')))  # Dibujar las fronteras de decisión
plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())
for i, j in enumerate(np.unique(y_set)):  # Dibujar los puntos de datos
    plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1],
                c=ListedColormap(('red', 'green', 'blue'))(i), label=j)
plt.title('Logistic Regression (Training set)')  # Título del gráfico
plt.xlabel('PC1')  # Etiqueta del eje X
plt.ylabel('PC2')  # Etiqueta del eje Y
plt.legend()  # Mostrar leyenda
plt.show()  # Mostrar el gráfico

# Visualising the Test set results (Visualización de los resultados del conjunto de prueba)
X_set, y_set = X_test, y_test  # Establecer las variables para el conjunto de prueba
X1, X2 = np.meshgrid(np.arange(start=X_set[:, 0].min() - 1, stop=X_set[:, 0].max() + 1, step=0.01),
                     np.arange(start=X_set[:, 1].min() - 1, stop=X_set[:, 1].max() + 1, step=0.01))  # Crear el grid para la visualización
plt.contourf(X1, X2, classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
             alpha=0.75, cmap=ListedColormap(('red', 'green', 'blue')))  # Dibujar las fronteras de decisión
plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())
for i, j in enumerate(np.unique(y_set)):  # Dibujar los puntos de datos
    plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1],
                c=ListedColormap(('red', 'green', 'blue'))(i), label=j)
plt.title('Logistic Regression (Test set)')  # Título del gráfico
plt.xlabel('PC1')  # Etiqueta del eje X
plt.ylabel('PC2')  # Etiqueta del eje Y
plt.legend()  # Mostrar leyenda
plt.show()  # Mostrar el gráfico
