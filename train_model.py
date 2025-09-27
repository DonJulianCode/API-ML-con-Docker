"""
Script para entrenar un modelo de clasificación de vinos
Dataset: Wine recognition dataset de sklearn
"""

import pandas as pd
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import pickle
import joblib

def train_wine_classifier():
    """
    Entrena un clasificador Random Forest para el dataset de vinos
    """
    print("Cargando dataset de vinos...")
    # Cargar dataset
    wine_data = load_wine()
    X = wine_data.data
    y = wine_data.target
    
    # Información del dataset
    print(f"Características del dataset:")
    print(f"- Número de muestras: {X.shape[0]}")
    print(f"- Número de características: {X.shape[1]}")
    print(f"- Clases: {wine_data.target_names}")
    print(f"- Nombres de características: {wine_data.feature_names[:5]}...")
    
    # Dividir datos en entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nDatos de entrenamiento: {X_train.shape[0]} muestras")
    print(f"Datos de prueba: {X_test.shape[0]} muestras")
    
    # Crear y entrenar el modelo
    print("\nEntrenando modelo Random Forest...")
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        max_depth=10
    )
    
    model.fit(X_train, y_train)
    
    # Evaluar el modelo
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nPrecisión del modelo: {accuracy:.4f}")
    print("\nReporte de clasificación:")
    print(classification_report(y_test, y_pred, target_names=wine_data.target_names))
    
    # Guardar el modelo
    print("\nGuardando modelo...")
    joblib.dump(model, 'modelo.pkl')
    
    # Guardar información adicional para la API
    model_info = {
        'feature_names': wine_data.feature_names,
        'target_names': wine_data.target_names.tolist(),
        'n_features': len(wine_data.feature_names),
        'accuracy': accuracy
    }
    
    with open('model_info.pkl', 'wb') as f:
        pickle.dump(model_info, f)
    
    print("Modelo guardado como 'modelo.pkl'")
    print("Información del modelo guardada como 'model_info.pkl'")
    
    return model, model_info

if __name__ == "__main__":
    model, info = train_wine_classifier()
    print("\n¡Entrenamiento completado exitosamente!")
