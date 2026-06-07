import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import joblib

np.random.seed(42)

N_SAMPLES = 5000
N_FEATURES = 10

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')

def generate_industrial_defect_dataset(n_samples=N_SAMPLES):
    features = {
        'temperature': np.random.normal(85, 15, n_samples),
        'vibration': np.random.exponential(2.0, n_samples),
        'pressure': np.random.normal(100, 20, n_samples),
        'humidity': np.random.uniform(30, 80, n_samples),
        'speed_rpm': np.random.normal(1500, 300, n_samples),
        'material_thickness': np.random.normal(5.0, 1.5, n_samples),
        'surface_roughness': np.random.exponential(1.0, n_samples),
        'color_uniformity': np.random.uniform(0.7, 1.0, n_samples),
        'length_deviation': np.random.normal(0, 0.5, n_samples),
        'width_deviation': np.random.normal(0, 0.3, n_samples),
    }

    df = pd.DataFrame(features)

    defect_profiles = {
        0: {  # No defect
            'temperature': (85, 5),
            'vibration': (2.0, 0.5),
            'pressure': (100, 10),
            'humidity': (55, 10),
            'speed_rpm': (1500, 150),
            'material_thickness': (5.0, 0.5),
            'surface_roughness': (1.0, 0.3),
            'color_uniformity': (0.95, 0.03),
            'length_deviation': (0, 0.1),
            'width_deviation': (0, 0.08),
            'weight': 0.40,
        },
        1: {  # Surface crack
            'temperature': (95, 10),
            'vibration': (4.5, 1.5),
            'pressure': (110, 15),
            'humidity': (45, 12),
            'speed_rpm': (1600, 200),
            'material_thickness': (4.5, 0.8),
            'surface_roughness': (3.5, 1.2),
            'color_uniformity': (0.75, 0.08),
            'length_deviation': (0.2, 0.15),
            'width_deviation': (0.1, 0.10),
            'weight': 0.15,
        },
        2: {  # Deformation
            'temperature': (90, 12),
            'vibration': (3.0, 1.0),
            'pressure': (130, 20),
            'humidity': (50, 10),
            'speed_rpm': (1400, 250),
            'material_thickness': (6.5, 1.8),
            'surface_roughness': (2.0, 0.8),
            'color_uniformity': (0.85, 0.06),
            'length_deviation': (1.2, 0.5),
            'width_deviation': (0.8, 0.4),
            'weight': 0.12,
        },
        3: {  # Corrosion
            'temperature': (105, 15),
            'vibration': (2.5, 0.8),
            'pressure': (95, 18),
            'humidity': (70, 10),
            'speed_rpm': (1450, 200),
            'material_thickness': (4.0, 1.0),
            'surface_roughness': (2.5, 1.0),
            'color_uniformity': (0.65, 0.10),
            'length_deviation': (0.1, 0.12),
            'width_deviation': (0.05, 0.08),
            'weight': 0.18,
        },
        4: {  # Material impurity
            'temperature': (80, 10),
            'vibration': (3.5, 1.2),
            'pressure': (105, 12),
            'humidity': (55, 15),
            'speed_rpm': (1550, 180),
            'material_thickness': (5.5, 1.2),
            'surface_roughness': (4.0, 1.5),
            'color_uniformity': (0.70, 0.12),
            'length_deviation': (0.15, 0.13),
            'width_deviation': (0.1, 0.09),
            'weight': 0.15,
        },
    }

    labels = []
    data = []
    for class_id, profile in defect_profiles.items():
        n_class = int(n_samples * profile['weight'])
        class_data = {}
        for feat in features.keys():
            mean, std = profile[feat]
            class_data[feat] = np.random.normal(mean, std, n_class)
        class_df = pd.DataFrame(class_data)
        class_df['defect_type'] = class_id
        data.append(class_df)
        labels.extend([class_id] * n_class)

    df = pd.concat(data, ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    defect_names = {
        0: 'Sin defecto',
        1: 'Grieta superficial',
        2: 'Deformación',
        3: 'Corrosión',
        4: 'Impureza material',
    }
    df['defect_label'] = df['defect_type'].map(defect_names)

    return df

if __name__ == '__main__':
    df = generate_industrial_defect_dataset()
    print(f"Dataset shape: {df.shape}")
    print(f"\nClass distribution:")
    print(df['defect_label'].value_counts())
    print(f"\nFirst 5 rows:")
    print(df.head())

    X = df.drop(columns=['defect_type', 'defect_label']).values
    y = df['defect_type'].values

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    np.savez_compressed(os.path.join(DATA_DIR, 'processed_data.npz'),
                        X_train=X_train_scaled, y_train=y_train,
                        X_val=X_val_scaled, y_val=y_val,
                        X_test=X_test_scaled, y_test=y_test)

    joblib.dump(scaler, os.path.join(DATA_DIR, 'scaler.pkl'))
    df.to_csv(os.path.join(DATA_DIR, 'defect_dataset.csv'), index=False)

    print("\nData preprocessing complete.")
    print(f"Train: {X_train_scaled.shape[0]}, Val: {X_val_scaled.shape[0]}, Test: {X_test_scaled.shape[0]}")
