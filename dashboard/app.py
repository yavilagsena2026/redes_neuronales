import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dash
from dash import dcc, html, Input, Output, callback, dash_table
import plotly.graph_objs as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
import json
from sklearn.metrics import confusion_matrix

DEFECT_NAMES = {
    0: 'Sin defecto',
    1: 'Grieta superficial',
    2: 'Deformación',
    3: 'Corrosión',
    4: 'Impureza material',
}

DEFECT_COLORS = {
    0: '#2ecc71',
    1: '#e74c3c',
    2: '#f39c12',
    3: '#9b59b6',
    4: '#e67e22',
}

app = dash.Dash(__name__, title='Panel de Monitoreo - Clasificación de Defectos')

app.layout = html.Div([
    html.Div([
        html.H1('Sistema de Clasificación de Defectos Industriales',
                style={'textAlign': 'center', 'color': '#2c3e50',
                       'padding': '20px', 'margin': '0',
                       'backgroundColor': '#ecf0f1',
                       'borderBottom': '4px solid #3498db'}),
        html.P('Dashboard interactivo para monitoreo del modelo de IA',
               style={'textAlign': 'center', 'color': '#7f8c8d',
                      'marginTop': '-10px', 'paddingBottom': '15px'})
    ]),

    dcc.Tabs([
        dcc.Tab(label='Resumen del Modelo', children=[
            html.Div(id='tab-resumen', className='tab-content', children=[
                html.Div(id='metric-cards', className='metric-container'),
                html.Div([
                    html.H3('Rendimiento por Clase', style={'marginTop': '30px'}),
                    html.Div(id='class-performance-table'),
                ]),
            ])
        ]),

        dcc.Tab(label='Curvas de Aprendizaje', children=[
            html.Div(id='tab-curvas', className='tab-content', children=[
                html.Div([
                    html.H3('Evolución del Entrenamiento'),
                    html.P('Seleccione las métricas a visualizar:'),
                    dcc.Checklist(
                        id='metric-selector',
                        options=[
                            {'label': ' Loss (Pérdida)', 'value': 'loss'},
                            {'label': ' Accuracy (Precisión)', 'value': 'acc'},
                            {'label': ' Tasa de Aprendizaje', 'value': 'lr'},
                        ],
                        value=['loss', 'acc'],
                        inline=True,
                        style={'marginBottom': '20px'}
                    ),
                    dcc.Graph(id='learning-curves-plot'),
                ]),
            ])
        ]),

        dcc.Tab(label='Matriz de Confusión', children=[
            html.Div(id='tab-matriz', className='tab-content', children=[
                html.H3('Matriz de Confusión'),
                html.P('Visualización de aciertos y errores del modelo'),
                dcc.RadioItems(
                    id='cm-mode',
                    options=[
                        {'label': ' Valores absolutos', 'value': 'count'},
                        {'label': ' Proporciones normalizadas', 'value': 'norm'},
                    ],
                    value='count',
                    inline=True,
                    style={'marginBottom': '20px'}
                ),
                dcc.Graph(id='confusion-matrix-plot'),
            ])
        ]),

        dcc.Tab(label='Curvas ROC', children=[
            html.Div(id='tab-roc', className='tab-content', children=[
                html.H3('Curvas ROC por Clase (One-vs-Rest)'),
                html.P('Área bajo la curva (AUC) como métrica de discriminación'),
                dcc.Graph(id='roc-plot'),
            ])
        ]),

        dcc.Tab(label='Datos de Entrada', children=[
            html.Div(id='tab-datos', className='tab-content', children=[
                html.H3('Conjunto de Datos Sintético - Defectos Industriales'),
                html.P('Vista previa de las primeras 100 muestras del dataset'),
                dcc.Dropdown(
                    id='class-filter',
                    placeholder='Filtrar por tipo de defecto...',
                    options=[{'label': v, 'value': k} for k, v in DEFECT_NAMES.items()],
                    multi=True,
                    style={'marginBottom': '20px'}
                ),
                html.Div(id='data-table-container'),
            ])
        ]),

        dcc.Tab(label='Distribución de Clases', children=[
            html.Div(id='tab-dist', className='tab-content', children=[
                html.H3('Distribución del Dataset'),
                html.P('Balance de clases y estadísticas descriptivas'),
                dcc.Graph(id='class-distribution-plot'),
                dcc.Graph(id='feature-distribution-plot'),
            ])
        ]),
    ], style={'fontSize': '14px'}),

    html.Div([
        html.Hr(),
        html.P(f'Proyecto Integrador - Clasificación de Defectos Industriales',
               style={'textAlign': 'center', 'color': '#95a5a6', 'fontSize': '12px'}),
    ], style={'marginTop': '30px', 'padding': '10px'}),
], style={'fontFamily': 'Segoe UI, Arial, sans-serif', 'margin': '0 auto', 'maxWidth': '1200px'})

def load_data():
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
    reports_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'reports')

    df = pd.read_csv(os.path.join(data_dir, 'defect_dataset.csv'))

    try:
        with open(os.path.join(reports_dir, 'test_results.json'), 'r') as f:
            results = json.load(f)
    except:
        results = {'test_accuracy': 0, 'test_precision_weighted': 0,
                   'test_recall_weighted': 0, 'test_f1_weighted': 0}

    try:
        history = np.load(os.path.join(reports_dir, 'history.npz'), allow_pickle=True)
        history = dict(history)
    except:
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'lr': []}

    try:
        test_targets = np.load(os.path.join(reports_dir, 'test_targets.npy'))
        test_preds = np.load(os.path.join(reports_dir, 'test_preds.npy'))
        test_probs = np.load(os.path.join(reports_dir, 'test_probs.npy'))
    except:
        test_targets = np.array([])
        test_preds = np.array([])
        test_probs = np.array([])

    return df, results, history, test_targets, test_preds, test_probs

@callback(
    Output('metric-cards', 'children'),
    Input('tab-resumen', 'children')
)
def update_metrics(_):
    _, results, _, _, _, _ = load_data()
    metrics = [
        ('Accuracy', results.get('test_accuracy', 0), '#2ecc71'),
        ('Precision', results.get('test_precision_weighted', 0), '#3498db'),
        ('Recall', results.get('test_recall_weighted', 0), '#f39c12'),
        ('F1-Score', results.get('test_f1_weighted', 0), '#9b59b6'),
    ]
    cards = []
    for name, value, color in metrics:
        cards.append(html.Div([
            html.H4(name, style={'color': color, 'margin': '0', 'fontSize': '14px'}),
            html.P(f'{value:.4f}', style={'fontSize': '28px', 'fontWeight': 'bold',
                                           'color': '#2c3e50', 'margin': '5px 0'}),
        ], style={
            'backgroundColor': 'white',
            'borderRadius': '10px',
            'padding': '15px 25px',
            'textAlign': 'center',
            'boxShadow': '0 2px 5px rgba(0,0,0,0.1)',
            'flex': '1',
            'minWidth': '150px',
            'borderTop': f'4px solid {color}',
        }))
    return html.Div(cards, style={'display': 'flex', 'gap': '15px', 'flexWrap': 'wrap',
                                   'justifyContent': 'center'})

@callback(
    Output('class-performance-table', 'children'),
    Input('tab-resumen', 'children')
)
def update_class_table(_):
    df, results, _, test_targets, test_preds, _ = load_data()
    if len(test_targets) == 0:
        return html.P('No hay datos de evaluación disponibles')

    from sklearn.metrics import precision_recall_fscore_support as prfs
    precision, recall, f1, support = prfs(test_targets, test_preds)

    table_data = []
    for i in range(len(precision)):
        table_data.append({
            'Clase': DEFECT_NAMES.get(i, f'Clase {i}'),
            'Precision': f'{precision[i]:.4f}',
            'Recall': f'{recall[i]:.4f}',
            'F1-Score': f'{f1[i]:.4f}',
            'Muestras': int(support[i]),
        })

    return dash_table.DataTable(
        columns=[{'name': k, 'id': k} for k in table_data[0].keys()],
        data=table_data,
        style_table={'overflowX': 'auto'},
        style_header={
            'backgroundColor': '#3498db',
            'color': 'white',
            'fontWeight': 'bold',
            'textAlign': 'center',
        },
        style_cell={
            'textAlign': 'center',
            'padding': '10px',
            'fontSize': '14px',
        },
        style_data_conditional=[
            {'if': {'filter_query': '{F1-Score} < 0.80'},
             'backgroundColor': '#fce4e4', 'color': '#c0392b'},
        ],
    )

@callback(
    Output('learning-curves-plot', 'figure'),
    Input('metric-selector', 'value')
)
def update_learning_curves(selected_metrics):
    _, _, history, _, _, _ = load_data()
    if not history or len(history.get('train_loss', [])) == 0:
        return go.Figure()

    fig = make_subplots(rows=1, cols=1)

    if 'loss' in selected_metrics:
        fig.add_trace(go.Scatter(y=history['train_loss'], mode='lines',
                                  name='Train Loss',
                                  line=dict(color='#3498db', width=2)))
        fig.add_trace(go.Scatter(y=history['val_loss'], mode='lines',
                                  name='Val Loss',
                                  line=dict(color='#e74c3c', width=2, dash='dash')))

    if 'acc' in selected_metrics:
        fig.add_trace(go.Scatter(y=history['train_acc'], mode='lines',
                                  name='Train Accuracy',
                                  line=dict(color='#2ecc71', width=2)))
        fig.add_trace(go.Scatter(y=history['val_acc'], mode='lines',
                                  name='Val Accuracy',
                                  line=dict(color='#e67e22', width=2, dash='dash')))

    if 'lr' in selected_metrics:
        fig.add_trace(go.Scatter(y=history['lr'], mode='lines',
                                  name='Learning Rate',
                                  line=dict(color='#9b59b6', width=2)))

    fig.update_layout(
        title='Curvas de Aprendizaje',
        xaxis_title='Época',
        yaxis_title='Valor',
        hovermode='x unified',
        template='plotly_white',
        height=500,
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
    )
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='#f0f0f0')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='#f0f0f0')

    return fig

@callback(
    Output('confusion-matrix-plot', 'figure'),
    Input('cm-mode', 'value')
)
def update_confusion_matrix(mode):
    _, results, _, test_targets, test_preds, _ = load_data()
    if len(test_targets) == 0:
        cm = np.array(results.get('confusion_matrix', []))
    else:
        cm = confusion_matrix(test_targets, test_preds)

    if len(cm) == 0:
        return go.Figure()

    if mode == 'norm':
        cm_display = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_display = np.nan_to_num(cm_display)
        fmt = '.2f'
    else:
        cm_display = cm
        fmt = 'd'

    labels = [DEFECT_NAMES[i] for i in range(cm.shape[0])]

    fig = px.imshow(cm_display,
                    x=labels, y=labels,
                    text_auto=fmt,
                    color_continuous_scale='Blues',
                    aspect='auto')

    fig.update_layout(
        title='Matriz de Confusión',
        xaxis_title='Predicción',
        yaxis_title='Valor Real',
        height=500,
        template='plotly_white',
    )
    fig.update_xaxes(tickangle=45)
    fig.update_yaxes(tickangle=0)

    annotations = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm_display[i][j]
            if mode == 'norm':
                text = f'{val:.2f}'
                if val > 0.5:
                    annotations.append(dict(
                        x=j, y=i, text=text,
                        showarrow=False,
                        font=dict(color='white', size=11)
                    ))
                else:
                    annotations.append(dict(
                        x=j, y=i, text=text,
                        showarrow=False,
                        font=dict(color='black', size=11)
                    ))
            else:
                annotations.append(dict(
                    x=j, y=i, text=str(int(val)),
                    showarrow=False,
                    font=dict(color='white' if val > cm.max() * 0.5 else 'black', size=11)
                ))

    fig.update_layout(annotations=annotations)
    return fig

@callback(
    Output('roc-plot', 'figure'),
    Input('tab-roc', 'children')
)
def update_roc(_):
    _, _, _, test_targets, test_preds, test_probs = load_data()
    if len(test_probs) == 0:
        return go.Figure()

    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import label_binarize

    n_classes = test_probs.shape[1]
    y_bin = label_binarize(test_targets, classes=range(n_classes))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    fig = go.Figure()
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], test_probs[:, i])
        roc_auc = auc(fpr, tpr)
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr, mode='lines',
            name=f'{DEFECT_NAMES[i]} (AUC={roc_auc:.3f})',
            line=dict(color=colors[i % len(colors)], width=2),
        ))

    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode='lines',
        name='Clasificador Aleatorio',
        line=dict(color='black', width=1, dash='dash'),
    ))

    fig.update_layout(
        title='Curvas ROC (One-vs-Rest)',
        xaxis_title='Tasa de Falsos Positivos (FPR)',
        yaxis_title='Tasa de Verdaderos Positivos (TPR)',
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1.05]),
        height=550,
        template='plotly_white',
        legend=dict(orientation='h', yanchor='bottom', y=-0.3, xanchor='center', x=0.5),
    )
    fig.add_annotation(x=0.6, y=0.2, text='Mejor', showarrow=False,
                       font=dict(size=12, color='gray'))
    fig.add_annotation(x=0.2, y=0.6, text='Peor', showarrow=False,
                       font=dict(size=12, color='gray'))

    return fig

@callback(
    Output('data-table-container', 'children'),
    Input('class-filter', 'value')
)
def update_data_table(selected_classes):
    df, _, _, _, _, _ = load_data()

    if selected_classes:
        df = df[df['defect_type'].isin(selected_classes)]

    display_df = df.head(100).copy()
    display_df = display_df.drop(columns=['defect_type'])
    display_df = display_df.rename(columns={'defect_label': 'Tipo de Defecto'})

    columns = [{'name': c, 'id': c} for c in display_df.columns]

    return dash_table.DataTable(
        columns=columns,
        data=display_df.to_dict('records'),
        page_size=15,
        style_table={'overflowX': 'auto'},
        style_header={
            'backgroundColor': '#3498db',
            'color': 'white',
            'fontWeight': 'bold',
        },
        style_cell={
            'textAlign': 'center',
            'padding': '8px',
            'fontSize': '12px',
        },
        style_data_conditional=[
            {'if': {'row_index': 'odd'},
             'backgroundColor': '#f8f9fa'},
        ],
    )

@callback(
    Output('class-distribution-plot', 'figure'),
    Input('tab-dist', 'children')
)
def update_class_distribution(_):
    df, _, _, _, _, _ = load_data()
    counts = df['defect_label'].value_counts()

    fig = px.bar(
        x=counts.index, y=counts.values,
        color=counts.index,
        color_discrete_map=DEFECT_COLORS,
        labels={'x': 'Tipo de Defecto', 'y': 'Cantidad de Muestras'},
        title='Distribución de Clases en el Dataset',
        text=counts.values,
    )
    fig.update_traces(textposition='outside')
    fig.update_layout(
        height=450,
        template='plotly_white',
        showlegend=False,
        xaxis_tickangle=-30,
    )
    return fig

@callback(
    Output('feature-distribution-plot', 'figure'),
    Input('tab-dist', 'children')
)
def update_feature_distribution(_):
    df, _, _, _, _, _ = load_data()
    feature_cols = [c for c in df.columns if c not in ['defect_type', 'defect_label']]
    n_cols = min(5, len(feature_cols))
    n_rows = (len(feature_cols) + n_cols - 1) // n_cols

    fig = make_subplots(rows=n_rows, cols=n_cols,
                        subplot_titles=feature_cols)

    for idx, feat in enumerate(feature_cols):
        row = idx // n_cols + 1
        col = idx % n_cols + 1
        for class_id in sorted(df['defect_type'].unique()):
            subset = df[df['defect_type'] == class_id][feat]
            fig.add_trace(
                go.Histogram(x=subset, name=DEFECT_NAMES[class_id],
                             opacity=0.6, nbinsx=30,
                             marker_color=DEFECT_COLORS.get(class_id, '#3498db'),
                             showlegend=(idx == 0)),
                row=row, col=col,
            )

    fig.update_layout(
        height=300 * n_rows,
        template='plotly_white',
        title_text='Distribución de Características por Clase',
        barmode='overlay',
    )
    fig.update_xaxes(title_text='Valor')
    fig.update_yaxes(title_text='Frecuencia')

    return fig

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8050)
