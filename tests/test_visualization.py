import pytest
from utils.demo_data import synthetic_predictions, synthetic_history
from utils.visualization import plot_regression_evaluation, plot_training_history, plot_station_errors, plot_feature_correlation, plot_sensor_quality
from utils._chart_data import chart_ready_data


def test_scientific_figure_generation_and_metadata(tmp_path):
    data=synthetic_predictions(n=12,stations=("A","B"))
    for path in (plot_regression_evaluation(data,tmp_path/'regression.png',svg=True),
                 plot_training_history(synthetic_history(),tmp_path/'loss.png',dataset_id='SYNTHETIC',model_id='NO-TRAINED-MODEL',early_stopping_epoch=12),
                 plot_station_errors(data,tmp_path/'stations.png'),
                 plot_feature_correlation(data[['actual','predicted']],tmp_path/'correlations.png',dataset_id='SYNTHETIC')):
        assert path.stat().st_size>0
    assert (tmp_path/'regression.svg').exists()
    assert chart_ready_data(data)[0]['target_unit']=='synthetic units'


def test_chronological_and_station_isolation(tmp_path):
    data=synthetic_predictions(n=12,stations=("A","B"))
    with pytest.raises(ValueError,match='Select one station'):
        plot_sensor_quality(data,tmp_path/'quality.png',measurement='actual',dataset_id='SYNTHETIC',target_unit='u')
    assert plot_sensor_quality(data,tmp_path/'quality.png',measurement='actual',dataset_id='SYNTHETIC',target_unit='u',station='A').exists()
    with pytest.raises(ValueError,match='chronological'):
        chart_ready_data(data.iloc[::-1])
