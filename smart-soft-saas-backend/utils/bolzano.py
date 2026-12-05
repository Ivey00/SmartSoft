"""Verified Bolzano source inventory and conservative, causal hourly reduction.

Raw source files are never edited. Timezone/fold ordering is not supplied by
the publisher; ambiguous Europe/Rome autumn clock hours cannot be inferred
from the timestamp-sorted CSV and are excluded from the modelling copy.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from .config import PROJECT_ROOT, DATASETS_DIR

REPORT_ROOT = DATASETS_DIR/'reports/co2'
PROCESSED_PATH = DATASETS_DIR/'processed/bolzano_2024_hourly.csv'
RAW_COLUMNS = ('Temperature','Humidity','CO2','Noise','Pressure')
MD5 = {2023:'55cad42273612c7ed6eef238b78f8bcf',2024:'0d82bc9ba02475934a19f522098f844c',
       2025:'10a75e3e455bab8e4f4fc83bb1e2e92d',2026:'6704bf400e4bd770a2aa019d7d2e837e'}
SOURCES = {
    'dataset':'https://zenodo.org/records/20098783',
    'measurement':'https://helpcenter.netatmo.com/hc/en-us/articles/360025147571-How-does-the-air-quality-measurement-work',
    'calibration':'https://helpcenter.netatmo.com/hc/en-us/articles/360025217051-How-do-I-calibrate-my-Smart-Indoor-Air-Quality-Monitor',
}


def raw_paths():
    return {year:(DATASETS_DIR/'HomeCoach_5min_2024.csv' if year==2024 else DATASETS_DIR/f'bolzano/raw/HomeCoach_5min_{year}.csv') for year in MD5}


def source_hashes():
    paths=[*raw_paths().values()]
    if PROCESSED_PATH.exists(): paths.append(PROCESSED_PATH)
    return {p.relative_to(PROJECT_ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def raw_frame(path):
    f=pd.read_csv(path)
    if list(f)!=['timestamp',*RAW_COLUMNS]: raise ValueError(f'Unexpected Bolzano columns: {list(f)}')
    f.timestamp=pd.to_datetime(f.timestamp,errors='raise')
    if f.timestamp.isna().any(): raise ValueError('Missing Bolzano timestamps.')
    for name in RAW_COLUMNS: f[name]=pd.to_numeric(f[name],errors='raise')
    return f


def hourly_copy(frame, minimum_count=9):
    """Closed-left bins labeled by their right edge; no future observations.

    Retain the publisher's naive clock. Remove ambiguous local-clock rows,
    rather than inventing their DST folds. Leave all unresolved hourly bins
    missing; training/validation/test splitting and scaler fitting occur later.
    """
    f=frame.copy(deep=True)
    ambiguous=f.timestamp.dt.tz_localize('Europe/Rome',ambiguous='NaT',nonexistent='NaT').isna()
    f=f.loc[~ambiguous].drop_duplicates().sort_values('timestamp',kind='stable')
    if f.timestamp.duplicated().any(): raise ValueError('Unresolved conflicting timestamps outside clock transitions.')
    invalid=(f.Temperature.lt(-273.15)|f.Humidity.lt(0)|f.Humidity.gt(100)|f.CO2.lt(0)|f.Pressure.le(0)|f.Noise.lt(0))
    f.loc[invalid,list(RAW_COLUMNS)]=np.nan
    grouped=f.set_index('timestamp')[list(RAW_COLUMNS)].resample('1h',closed='left',label='right')
    means=grouped.mean();counts=grouped.count()
    means=means.mask(counts.lt(minimum_count))
    means.index.name='timestamp'
    # Downstream code validates hourly gaps and rejects missing input windows.
    return means.reset_index(), {'clock_transition_rows_excluded':int(ambiguous.sum()),
        'exact_duplicate_rows_removed':int(frame.loc[~ambiguous].duplicated().sum()),
        'nonphysical_rows_masked':int(invalid.sum()),'minimum_readings_per_feature_per_hour':minimum_count,
        'hourly_coverage_counts':grouped.size().value_counts().sort_index().to_dict(),
        'timestamp_semantics':'Source-local naive clock; [hour-1,hour) observations labeled at hour. No DST fold or timezone is fabricated.',
        'timezone_limitation':'Europe/Rome is used only to identify potentially ambiguous/nonexistent civil hours, not to assert a verified acquisition timezone.',
        'missing_policy':'No interpolation, target filling or forward filling; insufficiently covered hourly cells remain NaN.',
        'peak_policy':'Hourly means reduce short-term peaks; raw values and hourly maxima remain available in the audit.'}


def generate_audit():
    REPORT_ROOT.mkdir(parents=True,exist_ok=True);(REPORT_ROOT/'figures').mkdir(exist_ok=True)
    inventory=[];frames={}
    for year,path in raw_paths().items():
        if not path.is_file(): raise FileNotFoundError(path)
        data=path.read_bytes();match=hashlib.md5(data).hexdigest()==MD5[year]
        if not match: raise ValueError(f'Official Zenodo checksum mismatch: {path}')
        f=raw_frame(path);frames[year]=f
        delta=f.timestamp.diff().dt.total_seconds()
        inventory.append({'year':year,'path':path.relative_to(PROJECT_ROOT).as_posix(),'bytes':len(data),
            'rows':len(f),'md5_verified':match,'sha256':hashlib.sha256(data).hexdigest(),
            'start':str(f.timestamp.min()),'end':str(f.timestamp.max()),'columns':list(f),
            'missing':f.isna().sum().to_dict(),'exact_duplicates':int(f.duplicated().sum()),
            'duplicate_timestamps':int(f.timestamp.duplicated().sum()),'backward_intervals':int(delta.lt(0).sum()),
            'interval_seconds_counts':{str(k):int(v) for k,v in delta.value_counts().head(15).items()},
            'gaps_over_15_minutes':int(delta.gt(900).sum()),'longest_interval_hours':float(delta.max()/3600),
            'statistics':f[list(RAW_COLUMNS)].describe(percentiles=[.01,.05,.5,.95,.99]).to_dict()})
    raw=frames[2024];processed,policy=hourly_copy(raw)
    if len(processed)>50000: raise ValueError('Lightweight observation budget exceeded.')
    if raw.CO2.nunique()<10 or raw.CO2.isna().mean()>.5: raise ValueError('Critical target-quality issue; stop before training.')
    PROCESSED_PATH.parent.mkdir(parents=True,exist_ok=True)
    encoded=processed.to_csv(index=False).encode('utf-8')
    if PROCESSED_PATH.exists() and PROCESSED_PATH.read_bytes()!=encoded: raise FileExistsError('A different processed dataset exists; review before replacing it.')
    if not PROCESSED_PATH.exists(): PROCESSED_PATH.write_bytes(encoded)
    from .visualization import _plt,_save
    plt=_plt()
    fig,axes=plt.subplots(2,1,figsize=(14,8),layout='constrained')
    axes[0].plot(processed.timestamp,processed.CO2,linewidth=.6,label='Hourly mean (coverage ≥9 readings)')
    peak=raw.set_index('timestamp').CO2.resample('1D').max()
    axes[0].plot(peak.index,peak,linewidth=.6,alpha=.5,label='Raw daily maximum')
    axes[0].set_ylabel('CO₂ (ppm)');axes[0].legend();axes[0].set_title('Bolzano 2024 · measured source signal; no model estimates')
    axes[1].hist(raw.CO2,bins=60,alpha=.65,label='Raw 5-minute readings');axes[1].set_xlabel('CO₂ (ppm)');axes[1].set_ylabel('Observations');axes[1].legend()
    _save(fig,REPORT_ROOT/'figures/source_and_distribution.png')
    corr=raw[list(RAW_COLUMNS)].corr()
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    im=axes[0].imshow(corr,vmin=-1,vmax=1,cmap='coolwarm');axes[0].set_xticks(range(5),RAW_COLUMNS,rotation=45);axes[0].set_yticks(range(5),RAW_COLUMNS);fig.colorbar(im,ax=axes[0],label='Pearson r')
    axes[0].set_title('Descriptive full-source correlations · not feature selection')
    miss=processed[list(RAW_COLUMNS)].isna().mean()*100
    axes[1].bar(miss.index,miss);axes[1].set_ylabel('Hourly missing cells (%)');axes[1].tick_params(axis='x',rotation=45);axes[1].set_title('Missing hourly values after coverage gate')
    _save(fig,REPORT_ROOT/'figures/correlation_and_missingness.png')
    fig,ax=plt.subplots(figsize=(14,4),layout='constrained');ax.imshow(processed[list(RAW_COLUMNS)].isna().T,aspect='auto',interpolation='nearest',cmap='Greys');ax.set_yticks(range(5),RAW_COLUMNS);ax.set_xlabel('Chronological hourly observation');ax.set_title('Missing-value heatmap · black = unavailable');_save(fig,REPORT_ROOT/'figures/missing_heatmap.png')
    z=(raw.CO2-raw.CO2.mean())/raw.CO2.std(ddof=0)
    result={'status':'SUITABLE_WITH_DOCUMENTED_LIMITATIONS','audit_completed_before_training':True,
        'sources':SOURCES,'citation':'Pozza, C. (2026). Indoor Environmental Quality – Residential Apartment, Bolzano, Italy (2023–2026). Zenodo. DOI 10.5281/zenodo.20098783. MODERATE GA 101069834.',
        'license':'CC BY 4.0; attribute the creator and identify aggregation/modifications.',
        'measurement_evidence':'Publisher identifies Netatmo HomeCoach; manufacturer explicitly describes a measured CO2 concentration channel and CO2 calibration. It is not described as VOC-derived eCO2. Exact optical design and traceable field calibration of this particular unit are not independently documented.',
        'manufacturer_accuracy_note':'Monitor support specifies +/-100 ppm; this is not an uncertainty interval for a trained estimator.',
        'location':'One south-facing residential living room, 25 m², Bolzano. No multi-room identifier is present.',
        'inventory':inventory,'original_total_rows':sum(len(f) for f in frames.values()),'selected_year':2024,
        'selected_raw_rows':len(raw),'processed_rows':len(processed),'processed_path':PROCESSED_PATH.relative_to(PROJECT_ROOT).as_posix(),
        'reduction_justification':'One complete calendar year at hourly resolution preserves seasonal chronology, matches the existing hourly utilities, and stays far below 50000 observations. Other years are audited, not merged into this initial benchmark.',
        'merge_assessment':'All four files have the same schema, one reported room and separate calendar-year ranges. Timestamp jitter, gaps and ambiguous civil-clock observations must be handled before any merge; no naive concatenation is used for modelling.',
        'policy':policy,'raw_co2_below_400_ppm':int(raw.CO2.lt(400).sum()),'raw_co2_above_5000_ppm':int(raw.CO2.gt(5000).sum()),
        'raw_three_sigma_co2_candidates':int(z.abs().gt(3).sum()),'target_min_max_ppm':[int(raw.CO2.min()),int(raw.CO2.max())],
        'raw_correlations':corr.to_dict(),'constant_features':[c for c in RAW_COLUMNS if raw[c].nunique()<=1],
        'processed_missing':processed[list(RAW_COLUMNS)].isna().sum().to_dict(),
        'limitations':['No independent reference analyzer, occupancy, ventilation/window truth or maintenance record.',
                      'Below-400 ppm values are retained as calibration candidates, not automatically rejected sensor faults.',
                      'Hourly averaging smooths short spikes; estimators target hourly concentration, not instantaneous 5-minute peaks.',
                      'One room/year cannot establish transfer to other rooms, sensor brands or DHT11 precision.',
                      'Timezone is unspecified; ambiguous clock-change rows are excluded and resulting gaps are not filled.'],
        'leakage_policy':'CO2 and all CO2-derived predictors excluded. All lags/rolls use physical input channels only. Global audit statistics never fit scalers, impute values or select hyperparameters.',
        'raw_hashes':source_hashes()}
    (REPORT_ROOT/'dataset_audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    lines=['# CO₂ Bolzano dataset audit','',f"Status: {result['status']}. Completed before any CO₂ model fitting.",'',
        f"All four official file MD5 values verified. {result['original_total_rows']:,} total raw rows; selected 2024: {len(raw):,} rows ({raw_paths()[2024].stat().st_size:,} bytes). Hourly modelling copy: {len(processed):,} rows ({PROCESSED_PATH.stat().st_size:,} bytes).",'',
        'Features A: Temperature (°C), Humidity (%), Noise (dB), Pressure (hPa). Features B: Temperature and Humidity only. Target: measured CO2 (ppm). No target history, occupancy label, Light, HumidityRatio or unrelated emissions-factor data is used.','',
        'The local 2024 MD5 matches Zenodo. The publisher identifies HomeCoach measurements; the manufacturer documents CO₂ measurement and calibration. Exact sensor internals and traceable calibration for this unit remain unverified.','',
        f"Clock-transition rows excluded: {policy['clock_transition_rows_excluded']}. Conflicting repeated autumn timestamps cannot be ordered into verified DST folds. They are not averaged as though they were duplicates. Hourly bins use at least 9 observations per channel, end labels, and no interpolation/filling.",'',
        f"Raw target range: {raw.CO2.min()}–{raw.CO2.max()} ppm; below 400 ppm: {result['raw_co2_below_400_ppm']:,}; 3-sigma descriptive candidates: {result['raw_three_sigma_co2_candidates']:,}. Peaks remain in raw data. No confirmed faults are inferred from these flags.",'',
        'Full per-file schema, intervals, missingness, duplicate counts, statistics, correlations, processing policy and hashes are in dataset_audit.json. Figures are in figures/.','',
        *['- '+x for x in result['limitations']], '', '## Attribution and primary sources','',
        result['citation'],'',*['- ['+key+']('+url+')' for key,url in SOURCES.items()], '',
        'CC BY 4.0 permits use/adaptation with attribution. This processed copy is an hourly aggregation with coverage gating and ambiguous-clock exclusions. It is not the unmodified source.']
    (REPORT_ROOT/'dataset_audit.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    result=generate_audit();print(json.dumps({key:result[key] for key in ('status','original_total_rows','selected_raw_rows','processed_rows','processed_missing')}))
