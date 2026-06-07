"""
Script principal para ejecutar todo el flujo del proyecto:
1. Generar dataset sintético
2. Entrenar modelo
3. Evaluar modelo y generar figuras
4. Iniciar dashboard (opcional)

Uso:
    python run_all.py              # Ejecuta todo excepto dashboard
    python run_all.py --dashboard  # Ejecuta todo e inicia dashboard
    python run_all.py --train      # Solo genera datos y entrena
    python run_all.py --evaluate   # Solo evaluación y figuras
    python run_all.py --dashboard-only  # Solo inicia dashboard
"""

import sys
import os
import subprocess
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def run_script(script_name, description):
    print(f"\n{'='*60}")
    print(f" {description}")
    print(f"{'='*60}")
    script_path = os.path.join(BASE_DIR, script_name)
    result = subprocess.run([sys.executable, script_path], cwd=BASE_DIR)
    if result.returncode != 0:
        print(f"ERROR: {description} failed with code {result.returncode}")
        sys.exit(result.returncode)
    print(f"✓ {description} completed successfully")
    return True

def main():
    parser = argparse.ArgumentParser(description='Pipeline de Clasificación de Defectos')
    parser.add_argument('--dashboard', action='store_true', help='Iniciar dashboard después del entrenamiento')
    parser.add_argument('--train', action='store_true', help='Solo generar datos y entrenar')
    parser.add_argument('--evaluate', action='store_true', help='Solo evaluar y generar figuras')
    parser.add_argument('--dashboard-only', action='store_true', help='Solo iniciar dashboard')
    args = parser.parse_args()

    if args.dashboard_only:
        run_script('dashboard/app.py', 'Iniciando Dashboard')
        return

    if args.evaluate:
        run_script('model/evaluate.py', 'Evaluación del modelo')
        return

    if args.train:
        run_script('data/generate_dataset.py', 'Generación de dataset sintético')
        run_script('model/train.py', 'Entrenamiento del modelo')
        return

    # Default: run all
    run_script('data/generate_dataset.py', 'Generación de dataset sintético')
    run_script('model/train.py', 'Entrenamiento del modelo')
    run_script('model/evaluate.py', 'Evaluación del modelo')

    if args.dashboard:
        print("\n Iniciando Dashboard en http://localhost:8050")
        run_script('dashboard/app.py', 'Iniciando Dashboard')

    print(f"\n{'='*60}")
    print(" Pipeline completado exitosamente")
    print(f"{'='*60}")
    print("\nArchivos generados:")
    print("  - data/defect_dataset.csv          Dataset completo")
    print("  - data/processed_data.npz          Datos procesados (train/val/test)")
    print("  - model/best_model.pth             Mejor modelo guardado")
    print("  - reports/test_results.json         Resultados de evaluación")
    print("  - reports/history.npz              Historial de entrenamiento")
    print("  - report/figures/*.png             Figuras para el informe")
    print("\nDashboard: http://localhost:8050 (ejecutar con --dashboard)")

if __name__ == '__main__':
    main()
