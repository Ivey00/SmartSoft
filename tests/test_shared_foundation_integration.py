import numpy as np
import pandas as pd
from utils.data_pipeline import prepare_dataset
from utils.model_adapters import adapt_for_model
from utils.metrics import evaluate_regression
from utils.persistence import create_experiment, discover_runs, read_predictions
from utils.result_schema import validate_inference_compatibility
from utils.supervision import SensorSupervisor
from utils.visualization import plot_regression_evaluation
from utils.animations import animate_predictions, export_html


def test_end_to_end_shared_interfaces_with_explicit_synthetic_predictions(make_frame,tmp_path):
    prepared=prepare_dataset('co',dataframe=make_frame(n=180),window_size=6)
    batch=prepared.validation.sequences.get_batch(np.arange(5))
    for model in ('lstm','cnn','mlp','linear'):
        adapted=adapt_for_model(prepared.validation,model).get_batch(np.arange(5))
        np.testing.assert_array_equal(adapted.sample_ids,batch.sample_ids)
        np.testing.assert_array_equal(adapted.original_targets,batch.original_targets)
    # Explicit fixture, not a trained model: fixed error added to physical labels.
    prediction=batch.original_targets+.25
    data=pd.DataFrame({'timestamp':pd.to_datetime(batch.target_timestamps),'dataset_id':'co','model_id':'lstm',
        'partition':'validation','actual':batch.original_targets,'predicted':prediction,'target_unit':prepared.target_unit,
        'sample_id':batch.sample_ids,'synthetic_demo':True})
    evaluation=evaluate_regression(data.actual,data.predicted,target_unit=prepared.target_unit,dataset_id='co',sample_ids=data.sample_id)
    assert evaluation['metrics']['rmse']==.25
    run=create_experiment('lstm','co',root=tmp_path/'synthetic-results',prepared=prepared,synthetic_demo=True,objective='SYNTHETIC integration fixture, no trained model')
    run.save_preparation(prepared); run.save_predictions(data); run.save_metrics({'validation':evaluation})
    validate_inference_compatibility(run.manifest,dataset_id='co',feature_names=prepared.feature_names,window_size=6,input_shape=(5,6,14),preprocessing_configuration=prepared.metadata['preprocessing_configuration'])
    figure=plot_regression_evaluation(data,tmp_path/'synthetic.png')
    animation=export_html(animate_predictions(data,max_frames=3),tmp_path/'synthetic.html')
    assert figure.exists() and animation.exists()
    supervisor=SensorSupervisor()
    record=supervisor.update(timestamp=data.timestamp.iloc[0],measured_value=float('nan'),predicted_value=float(prediction[0]),inputs_available=False)
    assert not record['output_available']
    assert read_predictions(run).sample_id.tolist()==data.sample_id.tolist()
    assert len(discover_runs(tmp_path/'synthetic-results',include_synthetic=True))==1
    assert discover_runs(tmp_path/'synthetic-results')==[]
