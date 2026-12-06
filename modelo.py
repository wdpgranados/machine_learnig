# 1. Importar librerías
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 2. Cargar dataset
df = pd.read_csv("casas.csv")

# 3. Explorar datos
print(df.head())

# 4. Limpiar datos
df = df.dropna()

# 5. Separar variables
X = df[["metros"]]
y = df["precio"]

# 6. Dividir dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Crear modelo
modelo = LinearRegression()

# 8. Entrenar modelo
modelo.fit(X_train, y_train)

# 9. Realizar predicciones
y_pred = modelo.predict(X_test)

# 10. Evaluar modelo
mse = mean_squared_error(y_test, y_pred)

print("MSE:", mse)
print("RMSE:", np.sqrt(mse))
print("R2:", r2_score(y_test, y_pred))

# 11. Predecir un nuevo precio
metros = float(input("Ingrese los metros cuadrados: "))

casa = pd.DataFrame({"metros": [metros]})
precio = modelo.predict(casa)

print(f"Precio estimado: S/ {precio[0]:.2f}")

# 12. Visualizar resultados
plt.scatter(X["metros"], y, color="blue")
plt.plot(X["metros"], modelo.predict(X), color="red")
plt.xlabel("Metros cuadrados")
plt.ylabel("Precio")
plt.title("Regresión lineal")
plt.show()
