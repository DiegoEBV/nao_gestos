"""
2_entrenar_modelo.py  —  Entrena y compara modelos de clasificacion (Python 3)

Lee el CSV generado por 1_preparar_dataset.py y entrena:
  - Random Forest
  - SVM
  - Red Neuronal (MLP)

Compara accuracy, genera reporte y guarda el mejor modelo en modelo.pkl

Instalacion:
    pip install scikit-learn pandas numpy matplotlib seaborn joblib
"""

import os
import argparse
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection    import train_test_split, cross_val_score
from sklearn.preprocessing      import StandardScaler
from sklearn.ensemble           import RandomForestClassifier
from sklearn.svm                import SVC
from sklearn.neural_network     import MLPClassifier
from sklearn.metrics            import (classification_report,
                                        confusion_matrix, accuracy_score)
from sklearn.pipeline           import Pipeline

NOMBRES_CLASES = {
    0: "0 dedos",
    1: "1 dedo",
    2: "2 dedos",
    3: "3 dedos",
    4: "4 dedos",
    5: "5 dedos",
}


# ── Carga de datos ──────────────────────────────────────────────────────────

def cargar_datos(csv_path):
    print("Cargando datos desde '%s'..." % csv_path)
    df = pd.read_csv(csv_path)
    print("  Total muestras: %d" % len(df))
    print("  Columnas:       %d features + 1 etiqueta" % (len(df.columns) - 1))
    print("  Clases:         %s" % sorted(df["etiqueta"].unique()))

    X = df.drop("etiqueta", axis=1).values
    y = df["etiqueta"].values
    return X, y


# ── Modelos a comparar ──────────────────────────────────────────────────────

def construir_modelos():
    """
    Cada modelo es un Pipeline con StandardScaler + clasificador.
    El scaler es importante para SVM y MLP.
    Random Forest no lo necesita pero no lo perjudica.
    """
    return {
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=100,
                max_depth=None,
                random_state=42,
                n_jobs=-1         # usar todos los núcleos
            ))
        ]),

        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(
                kernel="rbf",
                C=10,
                gamma="scale",
                probability=True,  # necesario para predict_proba
                random_state=42
            ))
        ]),

        "Red Neuronal (MLP)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(128, 64),  # 2 capas ocultas
                activation="relu",
                max_iter=500,
                random_state=42,
                early_stopping=True,
                validation_fraction=0.1
            ))
        ]),
    }


# ── Entrenamiento y evaluacion ──────────────────────────────────────────────

def entrenar_y_evaluar(X_train, X_test, y_train, y_test, modelos):
    resultados = {}

    for nombre, modelo in modelos.items():
        print("\n--- %s ---" % nombre)

        # Entrenar
        print("  Entrenando...")
        modelo.fit(X_train, y_train)

        # Evaluar en test
        y_pred    = modelo.predict(X_test)
        accuracy  = accuracy_score(y_test, y_pred)
        resultados[nombre] = {
            "modelo":   modelo,
            "accuracy": accuracy,
            "y_pred":   y_pred,
        }

        print("  Accuracy en test: %.4f (%.1f%%)" % (accuracy, accuracy * 100))
        print("\n  Reporte por clase:")
        etiquetas = sorted(set(y_test))
        nombres   = [NOMBRES_CLASES.get(e, str(e)) for e in etiquetas]
        print(classification_report(y_test, y_pred,
                                    labels=etiquetas,
                                    target_names=nombres))

    return resultados


# ── Visualizaciones ─────────────────────────────────────────────────────────

def graficar_comparacion(resultados, carpeta_salida):
    nombres    = list(resultados.keys())
    accuracies = [resultados[n]["accuracy"] * 100 for n in nombres]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(nombres, accuracies, color=["#2196F3", "#4CAF50", "#FF9800"])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Comparacion de modelos — Deteccion de dedos NAO")

    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                "%.1f%%" % acc, ha="center", fontsize=12, fontweight="bold")

    plt.tight_layout()
    ruta = os.path.join(carpeta_salida, "comparacion_modelos.png")
    plt.savefig(ruta, dpi=150)
    print("\nGráfica guardada: %s" % ruta)
    plt.close()


def graficar_matriz_confusion(y_test, y_pred, nombre_modelo, carpeta_salida):
    etiquetas = sorted(set(y_test))
    nombres   = [NOMBRES_CLASES.get(e, str(e)) for e in etiquetas]
    cm = confusion_matrix(y_test, y_pred, labels=etiquetas)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=nombres, yticklabels=nombres, ax=ax)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title("Matriz de confusión — %s" % nombre_modelo)

    plt.tight_layout()
    nombre_archivo = nombre_modelo.replace(" ", "_").replace("(", "").replace(")", "")
    ruta = os.path.join(carpeta_salida, "confusion_%s.png" % nombre_archivo)
    plt.savefig(ruta, dpi=150)
    print("Matriz guardada:  %s" % ruta)
    plt.close()


# ── Guardado del modelo ─────────────────────────────────────────────────────

def guardar_mejor_modelo(resultados, carpeta_salida):
    mejor_nombre = max(resultados, key=lambda n: resultados[n]["accuracy"])
    mejor_modelo = resultados[mejor_nombre]["modelo"]
    mejor_acc    = resultados[mejor_nombre]["accuracy"]

    ruta_modelo = os.path.join(carpeta_salida, "modelo.pkl")
    joblib.dump(mejor_modelo, ruta_modelo)

    # Guardar también metadata
    import json
    meta = {
        "modelo_elegido": mejor_nombre,
        "accuracy":       round(mejor_acc, 4),
        "clases":         NOMBRES_CLASES,
        "n_features":     63,  # 21 landmarks × 3 coordenadas
    }
    ruta_meta = os.path.join(carpeta_salida, "modelo_info.json")
    with open(ruta_meta, "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("\n=== Mejor modelo: %s (%.1f%%) ===" % (mejor_nombre, mejor_acc * 100))
    print("  Guardado en: %s" % ruta_modelo)
    print("  Info en:     %s" % ruta_meta)
    return ruta_modelo


# ── Entry point ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Entrenar modelo de gestos")
    parser.add_argument("--csv",     default="landmarks.csv",
                        help="CSV de landmarks (default: landmarks.csv)")
    parser.add_argument("--salida",  default="modelos/",
                        help="Carpeta de salida (default: modelos/)")
    parser.add_argument("--test",    type=float, default=0.2,
                        help="Fraccion de test (default: 0.2)")
    args = parser.parse_args()

    os.makedirs(args.salida, exist_ok=True)

    # 1. Cargar datos
    X, y = cargar_datos(args.csv)

    # 2. Dividir en train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=args.test,
        random_state=42,
        stratify=y       # mantener proporcion de clases
    )
    print("\nTrain: %d muestras | Test: %d muestras" % (len(X_train), len(X_test)))

    # 3. Entrenar y evaluar todos los modelos
    print("\n" + "="*50)
    print("ENTRENANDO MODELOS")
    print("="*50)
    modelos    = construir_modelos()
    resultados = entrenar_y_evaluar(X_train, X_test, y_train, y_test, modelos)

    # 4. Graficas
    print("\n" + "="*50)
    print("GENERANDO GRAFICAS")
    print("="*50)
    graficar_comparacion(resultados, args.salida)

    mejor = max(resultados, key=lambda n: resultados[n]["accuracy"])
    graficar_matriz_confusion(
        y_test,
        resultados[mejor]["y_pred"],
        mejor,
        args.salida
    )

    # 5. Guardar mejor modelo
    print("\n" + "="*50)
    print("GUARDANDO MODELO")
    print("="*50)
    guardar_mejor_modelo(resultados, args.salida)


if __name__ == "__main__":
    main()
