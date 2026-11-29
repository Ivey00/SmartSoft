import pytest
from utils.demo_data import synthetic_predictions, synthetic_history
from utils.animations import animate_predictions, animate_residuals, animate_training_history, animate_model_comparison, export_html, export_gif, export_preview


def test_html_frame_limits_controls_and_station_selection(tmp_path):
    data=synthetic_predictions(n=20,stations=('A','B'))
    with pytest.raises(ValueError,match='Select one station'):
        animate_predictions(data)
    figure=animate_predictions(data,station='A',max_frames=4,frame_stride=2)
    assert len(figure.frames)==4
    assert figure.layout.meta['source_rows']==20
    assert 'markers' in figure.data[0].mode
    assert 'SYNTHETIC' in figure.layout.title.text
    html=export_html(figure,tmp_path/'animation.html')
    content=html.read_text(encoding='utf-8')
    assert 'Play' in content and 'Pause' in content and 'sliders' in content
    assert export_preview(figure,tmp_path/'preview.png').stat().st_size>0
    assert export_gif(figure,tmp_path/'animation.gif',max_frames=2).read_bytes().startswith(b'GIF')


def test_residual_training_and_comparison_alignment(tmp_path):
    a=synthetic_predictions(n=10)
    b=synthetic_predictions(n=10,model_id='SYNTHETIC-estimator-B',seed=43)
    assert len(animate_residuals(a,max_frames=3).frames)==3
    training=animate_training_history(synthetic_history(),dataset_id='SYNTHETIC',model_id='TOY',max_frames=3)
    assert len(training.frames)==3 and 'markers' in training.data[0].mode
    assert len(training.data[2].x)==1
    assert len(animate_model_comparison({'a':a,'b':b},max_frames=3).frames)==3
    b.loc[0,'sample_id']='wrong'
    with pytest.raises(ValueError,match='identical samples'):
        animate_model_comparison({'a':a,'b':b})


def test_unsupported_time_gap_is_not_connected():
    import pandas as pd
    data=synthetic_predictions(n=8)
    data.loc[4:,'timestamp']+=pd.Timedelta(hours=3)
    figure=animate_predictions(data,max_frames=8)
    x=list(figure.frames[-1].data[0].x)
    assert x.count(None)>=3
