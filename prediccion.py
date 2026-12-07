import joblib
import pandas as pd

# Cargar el modelo entrenado
modelo = joblib.load("modelos/regresion_lineal.joblib")

# Mostrar los parámetros aprendidos
print("Coeficiente:", modelo.coef_)
print("Intercepto:", modelo.intercept_)

# Realizar una nueva predicción
casa = pd.DataFrame({"metros": [85]})

precio = modelo.predict(casa)

print(f"Precio estimado: S/ {precio[0]:,.2f}")
