"""
2_entrenar_modelo.py  —  Entrena y compara modelos de clasificacion (Python 3)

Lee el CSV generado por grabar_dataset.py y entrena:
  - Random Forest
  - SVM
  - Red Neuronal (MLP)

Compara con cross-validation de 5 folds (mas correcto que simple train/test).
Guarda el mejor modelo en modelos/modelo.pkl

Instalacion:
    pip install scikit-learn pandas numpy matplotlib seaborn joblib

Uso:
    python 2_entrenar_modelo.py
    python 2_entrenar_modelo.py --csv landmarks.csv --salida modelos/
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection  import (train_test_split,
                                      StratifiedKFold, cross_val_score)
from sklearn.preprocessing    import StandardScaler
from sklearn.impute            import SimpleImputer
from sklearn.ensemble         import RandomForestClassifier
from sklearn.svm              import SVC
from sklearn.neural_network   import MLPClassifier
from sklearn.metrics          import (classification_report,
                                      confusion_matrix, accuracy_score)
from sklearn.pipeline         import Pipeline

NOMBRES_CLASES = {
    0: "0 dedos",
    1: "1 dedo",
    2: "2 dedos",
    3: "3 dedos",
    4: "4 dedos",
    5: "5 dedos",
}


# ── Carga y limpieza de datos ───────────────────────────────────────────────

def cargar_datos(csv_path):
    print("Cargando datos desde '%s'..." % csv_path)
    df = pd.read_csv(csv_path)

    n_antes = len(df)

    # Reportar NaN antes de limpiar
    n_nan = df.isnull().any(axis=1).sum()
    if n_nan > 0:
        print("  WARN: %d filas con NaN detectadas — se eliminaran" % n_nan)
        df = df.dropna()
        print("  Filas eliminadas: %d" % (n_antes - len(df)))

    print("  Total muestras limpias: %d" % len(df))
    print("  Columnas: %d features + 1 etiqueta" % (len(df.columns) - 1))
    print("  Clases:   %s" % sorted(df["etiqueta"].unique()))

    # Distribucion por clase
    conteo = df["etiqueta"].value_counts().sort_index()
    print("\n  Distribucion:")
    for cls, n in conteo.items():
        nombre = NOMBRES_CLASES.get(int(cls), str(cls))
        barra  = "█" * (n // 30)
        print("    %s: %4d  %s" % (nombre, n, barra))

    X = df.drop("etiqueta", axis=1).values.astype(float)
    y = df["etiqueta"].values.astype(int)
    return X, y


# ── Modelos ─────────────────────────────────────────────────────────────────

def construir_modelos():
    """
    Cada modelo incluye:
      1. SimpleImputer  — reemplaza NaN residuales con la media
      2. StandardScaler — normaliza features
      3. Clasificador
    """
    return {
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler",  StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=20,          # limitar profundidad evita overfitting
                min_samples_leaf=3,    # minimo 3 muestras por hoja
                random_state=42,
                n_jobs=-1
            ))
        ]),

        "SVM": Pipeline([
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler",  StandardScaler()),
            ("clf", SVC(
                kernel="rbf",
                C=10,
                gamma="scale",
                probability=True,
                random_state=42
            ))
        ]),

        "Red Neuronal (MLP)": Pipeline([
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler",  StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                max_iter=500,
                random_state=42,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=20
            ))
        ]),
    }


# ── Evaluacion con cross-validation ────────────────────────────────────────

def evaluar_con_cv(X, y, modelos, n_folds=5):
    """
    Evalua cada modelo con StratifiedKFold de 5 folds.
    Mas correcto que un simple train/test split para datasets grabados
    en sesion unica (evita reportar 100% por muestras muy similares).
    """
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    resultados_cv = {}

    print("\n%s" % ("=" * 50))
    print("  CROSS-VALIDATION (%d folds)" % n_folds)
    print("=" * 50)

    for nombre, modelo in modelos.items():
        print("\n--- %s ---" % nombre)
        scores = cross_val_score(modelo, X, y, cv=cv,
                                 scoring="accuracy", n_jobs=-1)
        print("  Accuracy por fold: %s" % [round(s, 4) for s in scores])
        print("  Media:  %.4f (%.1f%%)" % (scores.mean(), scores.mean()*100))
        print("  Std:    %.4f" % scores.std())
        resultados_cv[nombre] = {
            "scores": scores,
            "media":  scores.mean(),
            "std":    scores.std(),
        }

    return resultados_cv


def entrenar_final_y_evaluar(X_train, X_test, y_train, y_test, modelos):
    """
    Entrena con train completo y evalua en test.
    Genera reportes detallados por clase.
    """
    resultados = {}

    print("\n%s" % ("=" * 50))
    print("  ENTRENAMIENTO FINAL (train/test 80/20)")
    print("=" * 50)

    for nombre, modelo in modelos.items():
        print("\n--- %s ---" % nombre)
        modelo.fit(X_train, y_train)
        y_pred   = modelo.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        resultados[nombre] = {
            "modelo":   modelo,
            "accuracy": accuracy,
            "y_pred":   y_pred,
        }

        print("  Accuracy test: %.4f (%.1f%%)" % (accuracy, accuracy*100))

        etiquetas = sorted(set(y_test))
        nombres   = [NOMBRES_CLASES.get(e, str(e)) for e in etiquetas]
        print(classification_report(y_test, y_pred,
                                    labels=etiquetas,
                                    target_names=nombres))

    return resultados


# ── Graficas ────────────────────────────────────────────────────────────────

def graficar_cv(resultados_cv, carpeta):
    nombres    = list(resultados_cv.keys())
    medias     = [resultados_cv[n]["media"] * 100 for n in nombres]
    stds       = [resultados_cv[n]["std"]   * 100 for n in nombres]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(nombres, medias, yerr=stds, capsize=8,
                  color=["#2196F3", "#4CAF50", "#FF9800"],
                  error_kw={"elinewidth": 2, "ecolor": "black"})
    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Comparacion de modelos — Cross Validation 5-fold")
    ax.axhline(y=90, color="red", linestyle="--", alpha=0.4, label="90%")
    ax.legend()

    for bar, media, std in zip(bars, medias, stds):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + std + 1,
                "%.1f%%\n±%.1f%%" % (media, std),
                ha="center", fontsize=10, fontweight="bold")

    plt.tight_layout()
    ruta = os.path.join(carpeta, "comparacion_cv.png")
    plt.savefig(ruta, dpi=150)
    print("\nGrafica guardada: %s" % ruta)
    plt.close()


def graficar_confusion(y_test, y_pred, nombre_modelo, carpeta):
    etiquetas = sorted(set(y_test))
    nombres   = [NOMBRES_CLASES.get(e, str(e)) for e in etiquetas]
    cm = confusion_matrix(y_test, y_pred, labels=etiquetas)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=nombres, yticklabels=nombres, ax=ax)
    ax.set_xlabel("Prediccion")
    ax.set_ylabel("Real")
    ax.set_title("Matriz de confusion — %s" % nombre_modelo)

    plt.tight_layout()
    nombre_f = nombre_modelo.replace(" ", "_").replace("(","").replace(")","")
    ruta = os.path.join(carpeta, "confusion_%s.png" % nombre_f)
    plt.savefig(ruta, dpi=150)
    print("Matriz guardada:  %s" % ruta)
    plt.close()


# ── Guardado ────────────────────────────────────────────────────────────────

def guardar_mejor(resultados_final, resultados_cv, carpeta):
    # Elegir mejor por CV (mas confiable)
    mejor = max(resultados_cv, key=lambda n: resultados_cv[n]["media"])
    modelo_final = resultados_final[mejor]["modelo"]
    acc_cv       = resultados_cv[mejor]["media"]
    std_cv       = resultados_cv[mejor]["std"]

    os.makedirs(carpeta, exist_ok=True)
    ruta_pkl  = os.path.join(carpeta, "modelo.pkl")
    ruta_info = os.path.join(carpeta, "modelo_info.json")

    joblib.dump(modelo_final, ruta_pkl)

    info = {
        "modelo_elegido": mejor,
        "accuracy_cv":    round(float(acc_cv), 4),
        "std_cv":         round(float(std_cv), 4),
        "accuracy_test":  round(float(resultados_final[mejor]["accuracy"]), 4),
        "clases":         NOMBRES_CLASES,
        "n_features":     63,
    }
    with open(ruta_info, "w") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print("\n%s" % ("=" * 50))
    print("  MEJOR MODELO: %s" % mejor)
    print("  CV Accuracy:  %.1f%% ± %.1f%%" % (acc_cv*100, std_cv*100))
    print("  Test Accuracy: %.1f%%" % (resultados_final[mejor]["accuracy"]*100))
    print("  Guardado en:  %s" % ruta_pkl)
    print("=" * 50)

    return ruta_pkl, mejor


# ── Entry point ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Entrenar modelo de gestos")
    parser.add_argument("--csv",    default="landmarks.csv")
    parser.add_argument("--salida", default="modelos/")
    parser.add_argument("--test",   type=float, default=0.2)
    parser.add_argument("--folds",  type=int,   default=5)
    args = parser.parse_args()

    os.makedirs(args.salida, exist_ok=True)

    # 1. Cargar y limpiar
    X, y = cargar_datos(args.csv)

    # 2. Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test, random_state=42, stratify=y
    )
    print("\nTrain: %d | Test: %d" % (len(X_train), len(X_test)))

    modelos = construir_modelos()

    # 3. Cross-validation (metrica principal)
    resultados_cv = evaluar_con_cv(X, y, modelos, n_folds=args.folds)

    # 4. Entrenamiento final con reporte detallado
    resultados_final = entrenar_final_y_evaluar(
        X_train, X_test, y_train, y_test, modelos
    )

    # 5. Graficas
    print("\n%s" % ("=" * 50))
    print("  GENERANDO GRAFICAS")
    print("=" * 50)
    graficar_cv(resultados_cv, args.salida)

    mejor_cv = max(resultados_cv, key=lambda n: resultados_cv[n]["media"])
    graficar_confusion(
        y_test,
        resultados_final[mejor_cv]["y_pred"],
        mejor_cv,
        args.salida
    )

    # 6. Guardar
    guardar_mejor(resultados_final, resultados_cv, args.salida)

    print("\nSiguiente paso:")
    print("  python servidor_deteccion_ml.py --modelo modelos/modelo.pkl")


if __name__ == "__main__":
    main()
