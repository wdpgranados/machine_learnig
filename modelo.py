"""
Proyecto Machine Learning
Predicción del precio de viviendas mediante regresión lineal.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ==========================================
# 1. CONFIGURACIÓN DEL PROYECTO
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET = BASE_DIR / "casas.csv"
MODELOS_DIR = BASE_DIR / "modelos"
RESULTADOS_DIR = BASE_DIR / "resultados"

TEST_SIZE = 0.2
RANDOM_STATE = 42


# ==========================================
# 2. CARGAR DATASET
# ==========================================


def cargar_dataset(ruta: Path) -> pd.DataFrame:
    """Carga y valida el archivo CSV."""

    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el dataset: {ruta}")

    df = pd.read_csv(ruta)

    columnas = ["metros", "precio"]

    if not all(columna in df.columns for columna in columnas):
        raise ValueError("El dataset debe contener metros y precio.")

    print("\nDataset cargado correctamente.")
    print(f"Registros encontrados: {len(df)}")
    print(df.head())

    return df


# ==========================================
# 3. LIMPIAR DATOS
# ==========================================


def limpiar_datos(df: pd.DataFrame) -> pd.DataFrame:
    """Elimina datos inválidos, nulos y duplicados."""

    df = df.copy()
    cantidad_original = len(df)

    df["metros"] = pd.to_numeric(df["metros"], errors="coerce")

    df["precio"] = pd.to_numeric(df["precio"], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["metros", "precio"])
    df = df.drop_duplicates(subset=["metros", "precio"])

    df = df[(df["metros"] > 0) & (df["precio"] > 0)]

    if len(df) < 10:
        raise ValueError(
            "Se necesitan al menos 10 registros válidos " "para este ejercicio."
        )

    print("\nLimpieza completada.")
    print(f"Registros eliminados: {cantidad_original - len(df)}")
    print(f"Registros válidos: {len(df)}")

    return df


# ==========================================
# 4. ENTRENAR MODELO
# ==========================================


def entrenar_modelo(X_train, y_train) -> LinearRegression:
    """Crea y entrena el modelo de regresión lineal."""

    modelo = LinearRegression()

    modelo.fit(X_train, y_train)

    print("\nModelo entrenado correctamente.")

    print(f"Coeficiente: {modelo.coef_[0]:.2f}")
    print(f"Intercepto: {modelo.intercept_:.2f}")

    return modelo


# ==========================================
# 5. EVALUAR MODELO
# ==========================================


def evaluar_modelo(modelo, X_test, y_test):
    """Calcula las métricas de evaluación."""

    y_pred = modelo.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\n===== EVALUACIÓN DEL MODELO =====")

    print(f"MSE:  {mse:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAE:  {mae:.2f}")
    print(f"R²:   {r2:.4f}")

    comparacion = pd.DataFrame(
        {"Precio real": y_test.to_numpy(), "Precio estimado": y_pred}
    )

    print("\nComparación de resultados:")
    print(comparacion.round(2))


# ==========================================
# 6. GUARDAR MODELO
# ==========================================


def guardar_modelo(modelo):
    """Guarda el modelo entrenado en un archivo."""

    MODELOS_DIR.mkdir(exist_ok=True)

    ruta = MODELOS_DIR / "regresion_lineal.joblib"

    joblib.dump(modelo, ruta)

    print(f"\nModelo guardado en: {ruta}")


# ==========================================
# 7. REALIZAR PREDICCIONES
# ==========================================


def predecir_precio(modelo, minimo, maximo):
    """Solicita datos al usuario y predice precios."""

    while True:

        entrada = input("\nIngrese los metros cuadrados " "(o escriba salir): ").strip()

        if entrada.lower() == "salir":
            break

        try:
            metros = float(entrada)

            if not np.isfinite(metros) or metros <= 0:
                print("Ingrese un número positivo y finito.")
                continue

            if metros < minimo or metros > maximo:
                print("Aviso: el valor está fuera del rango " "de entrenamiento.")

            vivienda = pd.DataFrame({"metros": [metros]})

            precio = modelo.predict(vivienda)[0]

            print(f"Precio estimado: S/ {precio:,.2f}")

        except ValueError:

            print("Error: ingrese un número válido.")


# ==========================================
# 8. VISUALIZAR RESULTADOS
# ==========================================


def visualizar_resultados(modelo, X, y):
    """Genera y guarda el gráfico de regresión."""

    RESULTADOS_DIR.mkdir(exist_ok=True)

    X_ordenado = X.sort_values("metros")

    plt.figure(figsize=(10, 6))

    plt.scatter(X["metros"], y, color="#2563eb", label="Datos reales", s=65)

    plt.plot(
        X_ordenado["metros"],
        modelo.predict(X_ordenado),
        color="#dc2626",
        linewidth=2,
        label="Regresión lineal",
    )

    plt.title("Predicción del precio de viviendas")
    plt.xlabel("Metros cuadrados (m²)")
    plt.ylabel("Precio (S/)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    ruta = RESULTADOS_DIR / "regresion_lineal.png"

    plt.savefig(ruta, dpi=300)
    plt.show()
    plt.close()


# ==========================================
# 9. FUNCIÓN PRINCIPAL
# ==========================================


def main():

    print("=" * 45)
    print("SISTEMA DE PREDICCIÓN DE VIVIENDAS")
    print("=" * 45)

    # Cargar y limpiar
    df = cargar_dataset(DATASET)
    df = limpiar_datos(df)

    # Separar variables
    X = df[["metros"]]
    y = df["precio"]

    # Dividir datos
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    print(f"\nDatos de entrenamiento: {len(X_train)}")
    print(f"Datos de prueba: {len(X_test)}")

    # Entrenar
    modelo = entrenar_modelo(X_train, y_train)

    # Evaluar
    evaluar_modelo(modelo, X_test, y_test)

    # Guardar
    guardar_modelo(modelo)

    # Consultar precios
    predecir_precio(modelo, X_train["metros"].min(), X_train["metros"].max())

    # Graficar
    visualizar_resultados(modelo, X, y)


# ==========================================
# 10. PUNTO DE ENTRADA
# ==========================================

if __name__ == "__main__":

    try:
        main()

    except (FileNotFoundError, ValueError, OSError) as error:

        print(f"\nError: {error}")
    