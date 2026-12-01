import pandas as pd
import pytest
from utils.demo_data import synthetic_predictions
from utils.fault_simulation import inject_fault


@pytest.mark.parametrize('fault',['spike','offset','drift','frozen','missing','disconnection'])
def test_all_fault_types_are_copies_with_reproducible_truth(fault):
    data=synthetic_predictions(n=24)
    original=data.copy(deep=True)
    result=inject_fault(data,column='actual',fault_type=fault,start='2024-01-01 06:00',duration_hours=6,magnitude=4,station='A')
    repeat=inject_fault(data,column='actual',fault_type=fault,start='2024-01-01 06:00',duration_hours=6,magnitude=4,station='A')
    pd.testing.assert_frame_equal(data,original)
    pd.testing.assert_frame_equal(result.modified,repeat.modified)
    assert result.event['synthetic_injection']
    assert result.fault_mask.sum()==(1 if fault=='spike' else 6)
    if fault=='disconnection': assert not result.measurement_received.loc[result.fault_mask].any()


def test_injection_station_isolation_and_test_restriction():
    data=synthetic_predictions(n=24,stations=('A','B'))
    result=inject_fault(data,column='actual',fault_type='offset',start='2024-01-01 06:00',duration_hours=6,station='A')
    pd.testing.assert_frame_equal(data.loc[data.station.eq('B')],result.modified.loc[data.station.eq('B')])
    with pytest.raises(ValueError): inject_fault(data,column='actual',fault_type='missing',start='2024-01-01',partition='test',station='A')
