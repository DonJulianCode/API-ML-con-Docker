"""
API Flask para clasificación de vinos usando modelo entrenado
"""

from flask import Flask, request, jsonify
import joblib
import pickle
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine

# Inicializar la aplicación Flask
app = Flask(__name__)

# Cargar el modelo y la información
try:
    model = joblib.load('modelo.pkl')
    with open('model_info.pkl', 'rb') as f:
        model_info = pickle.load(f)
    print("Modelo cargado exitosamente")
    print(f"Características esperadas: {model_info['n_features']}")
except Exception as e:
    print(f"Error cargando el modelo: {e}")
    model = None
    model_info = None

@app.route('/', methods=['GET'])
def home():
    """Endpoint de bienvenida"""
    return jsonify({
        'mensaje': '¡Bienvenido a la API de Clasificación de Vinos!',
        'descripcion': 'Esta API predice el tipo de vino basado en sus características químicas',
        'endpoints': {
            '/': 'Mensaje de bienvenida',
            '/predict': 'Realizar predicción (POST)',
            '/info': 'Información del modelo',
            '/health': 'Estado de salud de la API'
        },
        'ejemplo_uso': {
            'url': '/predict',
            'metodo': 'POST',
            'formato': 'JSON con las 13 características del vino'
        }
    })

@app.route('/info', methods=['GET'])
def model_info_endpoint():
    """Información sobre el modelo"""
    if model_info is None:
        return jsonify({'error': 'Modelo no disponible'}), 500
    
    return jsonify({
        'modelo': 'Random Forest Classifier',
        'precision': f"{model_info['accuracy']:.4f}",
        'caracteristicas_necesarias': model_info['n_features'],
        'clases_prediccion': model_info['target_names'],
        'nombres_caracteristicas': model_info['feature_names']
    })

@app.route('/health', methods=['GET'])
def health_check():
    """Verificar estado de salud de la API"""
    status = 'OK' if model is not None else 'ERROR'
    return jsonify({
        'status': status,
        'modelo_cargado': model is not None,
        'version': '1.0.0'
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Realizar predicción de tipo de vino"""
    if model is None:
        return jsonify({'error': 'Modelo no disponible'}), 500
    
    try:
        # Obtener datos de la solicitud
        data = request.get_json()
        
        if data is None:
            return jsonify({'error': 'No se proporcionaron datos JSON'}), 400
        
        # Verificar si se proporcionaron las características
        if 'features' not in data:
            return jsonify({
                'error': 'Campo "features" requerido',
                'formato_esperado': {
                    'features': 'lista de 13 valores numéricos'
                }
            }), 400
        
        features = data['features']
        
        # Validar número de características
        if len(features) != model_info['n_features']:
            return jsonify({
                'error': f'Se esperan {model_info["n_features"]} características, se recibieron {len(features)}',
                'caracteristicas_esperadas': model_info['feature_names']
            }), 400
        
        # Convertir a numpy array y hacer predicción
        features_array = np.array(features).reshape(1, -1)
        prediction = model.predict(features_array)
        prediction_proba = model.predict_proba(features_array)
        
        # Preparar respuesta
        predicted_class = model_info['target_names'][prediction[0]]
        confidence_scores = {
            model_info['target_names'][i]: float(prediction_proba[0][i]) 
            for i in range(len(model_info['target_names']))
        }
        
        return jsonify({
            'prediccion': predicted_class,
            'clase_numerica': int(prediction[0]),
            'confianza_maxima': float(max(prediction_proba[0])),
            'probabilidades': confidence_scores,
            'caracteristicas_recibidas': len(features)
        })
        
    except ValueError as e:
        return jsonify({'error': f'Error en los datos: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': f'Error interno: {str(e)}'}), 500

@app.route('/predict/ejemplo', methods=['GET'])
def ejemplo_prediccion():
    """Ejemplo de predicción usando datos del dataset original"""
    if model is None:
        return jsonify({'error': 'Modelo no disponible'}), 500
    
    # Cargar un ejemplo del dataset original
    wine_data = load_wine()
    ejemplo_idx = 0  # Usar la primera muestra
    ejemplo_features = wine_data.data[ejemplo_idx].tolist()
    ejemplo_real = wine_data.target_names[wine_data.target[ejemplo_idx]]
    
    # Hacer predicción
    features_array = np.array(ejemplo_features).reshape(1, -1)
    prediction = model.predict(features_array)
    prediction_proba = model.predict_proba(features_array)
    predicted_class = model_info['target_names'][prediction[0]]
    
    return jsonify({
        'ejemplo_caracteristicas': ejemplo_features,
        'clase_real': ejemplo_real,
        'prediccion': predicted_class,
        'confianza': float(max(prediction_proba[0])),
        'coincide': ejemplo_real == predicted_class,
        'nota': 'Este es un ejemplo usando datos reales del dataset'
    })

if __name__ == '__main__':
    print("Iniciando API de Clasificación de Vinos...")
    print("Endpoints disponibles:")
    print("- GET  /         : Bienvenida")
    print("- GET  /info     : Información del modelo") 
    print("- GET  /health   : Estado de salud")
    print("- POST /predict  : Realizar predicción")
    print("- GET  /predict/ejemplo : Ejemplo de predicción")
    
    app.run(host='0.0.0.0', port=5000, debug=True)
