"""Clearly labeled synthetic visualization artifacts; no trained-model results."""

import json
from .config import DATASETS_DIR
from .demo_data import synthetic_predictions, synthetic_history
from .visualization import plot_regression_evaluation, plot_training_history, plot_station_errors, plot_feature_correlation, plot_metric_comparison, plot_model_time_series, plot_sensor_quality
from .animations import animate_predictions, animate_residuals, animate_training_history, animate_model_comparison, export_html, export_gif, export_preview
from .metrics import evaluate_regression


def generate_visualization_demo():
    output=DATASETS_DIR/'reports'/'visualization_demo'
    output.mkdir(parents=True,exist_ok=True)
    a=synthetic_predictions(stations=('A','B'))
    b=synthetic_predictions(stations=('A','B'),model_id='SYNTHETIC-estimator-B',seed=43)
    plot_regression_evaluation(a,output/'synthetic_regression.png')
    plot_training_history(synthetic_history(),output/'synthetic_training_loss.png',dataset_id='SYNTHETIC',model_id='TOY-RECORDED-HISTORY',early_stopping_epoch=12)
    plot_station_errors(a,output/'synthetic_station_errors.png')
    plot_feature_correlation(a[['actual','predicted']],output/'synthetic_correlations.png',dataset_id='SYNTHETIC-ONLY')
    evaluations={name:evaluate_regression(frame.actual,frame.predicted,target_unit='synthetic units',dataset_id='SYNTHETIC',sample_ids=frame.sample_id) for name,frame in [('toy-A',a),('toy-B',b)]}
    plot_metric_comparison(evaluations,output/'synthetic_metric_comparison.png')
    plot_model_time_series({'toy-A':a,'toy-B':b},output/'synthetic_model_comparison.png')
    quality=a.loc[a.station.eq('A')].copy()
    quality.loc[quality.index[12:16],'actual']=float('nan')
    quality['anomaly_flag']=False
    quality.loc[quality.index[24:27],'anomaly_flag']=True
    plot_sensor_quality(quality,output/'synthetic_missing_anomaly.png',measurement='actual',dataset_id='SYNTHETIC',target_unit='synthetic units',station='A')
    figures={
        'actual_vs_predicted':animate_predictions(a,station='A',max_frames=24),
        'residual_evolution':animate_residuals(a,station='A',max_frames=24),
        'training_progress':animate_training_history(synthetic_history(),dataset_id='SYNTHETIC',model_id='TOY-HISTORY'),
        'model_comparison':animate_model_comparison({'toy-A':a,'toy-B':b},station='A',max_frames=24),
    }
    for name,figure in figures.items():
        export_html(figure,output/f'synthetic_{name}.html',standalone=False)
        export_preview(figure,output/f'synthetic_{name}_preview.png')
    export_gif(figures['actual_vs_predicted'],output/'synthetic_actual_vs_predicted.gif',max_frames=8)
    (output/'demo_metadata.json').write_text(json.dumps({'synthetic_only':True,'no_trained_models':True,'evaluation':evaluations,'animations':list(figures)},indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (output/'README.md').write_text('# SYNTHETIC visualization demonstrations\n\nAll signals, prediction errors and discrete loss records are synthetic test fixtures. No model was trained and these are not SmartSoft benchmark results. HTMLs use a local shared Plotly bundle and work offline. GIF/PNG are bounded display exports; display frame limits do not change evaluation sample counts.\n',encoding='utf-8')
    return output


if __name__=='__main__':
    print(generate_visualization_demo())
