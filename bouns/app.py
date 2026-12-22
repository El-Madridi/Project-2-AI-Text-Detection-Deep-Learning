import sys, json, gc, time, math
from pathlib import Path
import pandas as pd
import streamlit as st
import torch
CUDA_AVAILABLE = torch.cuda.is_available()
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
ART = ROOT / 'artifacts'
st.set_page_config(page_title='Text Intelligence', page_icon='🔎', layout='wide')
st.markdown('''<style>.block-container{max-width:1200px;padding-top:2rem} [data-testid="stMetric"]{border:1px solid #64748b44;border-radius:14px;padding:16px} .hero{background:linear-gradient(120deg,#14213d,#155e75);padding:26px;border-radius:18px;color:white;margin-bottom:24px;border:1px solid #38bdf833;box-shadow:0 8px 24px #0002}.hero h1{color:white;margin:0;font-size:2rem}.hero p{color:#dbeafe;margin:8px 0 0} [data-testid="stForm"]{border-radius:16px;padding:20px} .stButton button,.stFormSubmitButton button,.stDownloadButton button{border-radius:10px;font-weight:600} [data-testid="stSidebar"]{border-right:1px solid #64748b33}</style>''', unsafe_allow_html=True)
st.sidebar.title('Text Intelligence')
st.sidebar.caption('English text classification')
page = st.sidebar.radio('Workspace', ['AI Text Detection','GPU & Resource Comparison'])
st.sidebar.divider()
st.sidebar.caption('HC3 English • 4 architectures • 8 configurations')
try:
    original = pd.read_csv(ART/'test_results.csv')
    results = pd.read_csv(ART/'test_results_v2.csv')
    assert len(original)==len(results)==8 and original.run.is_unique and results.run.is_unique and set(original.run)==set(results.run)
    histories = {r:json.loads((ART/'runs'/r/'history.json').read_text(encoding='utf-8')) for r in original.run}
    runs = {f"{h['config']['kind'].upper() if h['config']['kind']!='roberta' else 'RoBERTa'} · {'Raw' if h['config']['variant']=='raw' else 'Preprocessed'}":r for r,h in histories.items()}
    assert len(runs)==8
except Exception as e:
    st.error(f'Project artifacts unavailable or inconsistent: {e}'); st.stop()

def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',unsafe_allow_html=True)

def infer(run, text, device_name):
    import torch
    import textcommon as T
    device = torch.device(device_name)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Choose CPU.')
    detector=None
    try:
        if device.type=='cuda':
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        start=time.perf_counter()
        detector=T.Detector(run,device=device)
        if device.type=='cuda': torch.cuda.synchronize(device)
        load_ms=(time.perf_counter()-start)*1000
        detector.predict(text) # warm-up
        if device.type=='cuda': torch.cuda.synchronize(device)
        start=time.perf_counter(); result=detector.predict(text)
        if device.type=='cuda': torch.cuda.synchronize(device)
        elapsed=(time.perf_counter()-start)*1000
        p=float(result['ai_probability'])
        if not math.isfinite(p) or not 0<=p<=1: raise ValueError('Invalid model probability')
        return dict(result,run=run,device=device_name,load_ms=load_ms,inference_ms=elapsed,parameters=sum(x.numel() for x in detector.model.parameters()),peak_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None)
    finally:
        del detector; gc.collect()
        if device.type=='cuda': torch.cuda.empty_cache()

if page=='AI Text Detection':
    hero('Text Intelligence','AI text detection • English language analysis')
    with st.form('detect'):
        text=st.text_area('Text to analyze',height=220,max_chars=20000,placeholder='Paste English text here…')
        a,b=st.columns([2,1]); name=a.selectbox('Model configuration',list(runs),index=list(runs).index('RoBERTa · Raw') if 'RoBERTa · Raw' in runs else 0)
        device=b.selectbox('Compute device',['cpu','cuda'] if CUDA_AVAILABLE else ['cpu'],help='Select the inference device.')
        go=st.form_submit_button('Analyze text',type='primary',use_container_width=True)
    if go:
        st.session_state.pop('prediction',None)
        if not text.strip(): st.warning('Enter non-empty text.')
        else:
            try:
                with st.spinner('Loading trained checkpoint and analyzing…'):
                    st.session_state.prediction=infer(runs[name],text,device)
            except Exception as e: st.error(f'Inference failed: {e}')
    if 'prediction' in st.session_state:
        r=st.session_state.prediction; p=r['ai_probability']
        st.subheader('Analysis result'); st.caption(f"Checkpoint: {r['run']} | Device: {r['device']}")
        a,b,c=st.columns(3); a.metric('Model prediction','AI-generated' if r['predicted_class']==1 else 'Human'); b.metric('AI probability',f'{p:.2%}'); c.metric('Human probability',f'{1-p:.2%}')
        st.progress(p,text='AI probability'); st.caption('Estimated classification; not a definitive authorship determination.'); st.caption(f"Decision threshold: {r['threshold']:.2f} | Warm single-text pipeline: {r['inference_ms']:.1f} ms | Load: {r['load_ms']:.0f} ms")
        st.download_button('Export result',json.dumps(r,indent=2),'prediction.json','application/json')
else:
    hero('GPU & Resource Comparison','Measured project results • performance and efficiency')
    df=results.copy(); df['configuration']=df.run.map({v:k for k,v in runs.items()})
    df['Accuracy (%)']=100*df.accuracy; df['F1 (%)']=100*df.f1
    df['Selected training (min)']=df.run.map(lambda r:histories[r]['train_time_sec']/60)
    df['Trainable parameters (M)']=df.run.map(lambda r:histories[r]['trainable_params']/1e6)
    df['Forward ms/text']=df.ms_per_text
    a,b,c=st.columns(3); a.metric('Configurations',len(df)); b.metric('Highest recorded test accuracy',f'{df.accuracy.max():.2%}'); c.metric('Lowest recorded forward time',f'{df.ms_per_text.min():.3f} ms')
    st.caption('Source: artifacts/test_results_v2.csv and selected run histories. Training time excludes prerequisite stages. Trainable parameters are not total deployed parameters.')
    cols=['configuration','Accuracy (%)','F1 (%)','Forward ms/text','Selected training (min)','Trainable parameters (M)']
    st.dataframe(df[cols].round(3),hide_index=True,use_container_width=True)
    a,b=st.columns(2)
    with a: st.subheader('Test accuracy'); st.bar_chart(df.set_index('configuration')['Accuracy (%)'])
    with b: st.subheader('Forward latency'); st.bar_chart(df.set_index('configuration')['Forward ms/text'])
    a,b=st.columns(2)
    with a: st.subheader('Selected training time'); st.bar_chart(df.set_index('configuration')['Selected training (min)'])
    with b: st.subheader('Trainable parameters'); st.bar_chart(df.set_index('configuration')['Trainable parameters (M)'])
    st.download_button('Download saved comparison',df[cols].to_csv(index=False),'resource_comparison.csv','text/csv')
    st.divider(); st.subheader('Live GPU benchmark')
    st.caption('Measures warm single-text latency and peak PyTorch allocated memory.')
    if not CUDA_AVAILABLE:
        st.caption('CUDA is unavailable on this device. Saved comparison results remain accessible.')
    chosen=st.multiselect('Configurations to benchmark',list(runs),default=list(runs))
    if st.button('Run GPU benchmark',disabled=not CUDA_AVAILABLE or not chosen,type='primary'):
        records=[]
        for name in chosen:
            try:
                with st.spinner(f'Benchmarking {name}…'):
                    r=infer(runs[name],'A hash table maps keys to values using a hash function. Collisions can be resolved using chaining.', 'cuda')
                    records.append(dict(configuration=name,**{k:r[k] for k in ['device','load_ms','inference_ms','parameters','peak_mib']}))
            except Exception as e: st.error(f'{name}: {e}')
        st.session_state.benchmark=records
    if st.session_state.get('benchmark'):
        live=pd.DataFrame(st.session_state.benchmark); st.dataframe(live.round(3),hide_index=True,use_container_width=True)
        st.bar_chart(live.set_index('configuration')['peak_mib']); st.download_button('Export measured GPU results',live.to_csv(index=False),'gpu_benchmark.csv','text/csv')
        st.caption('Single illustrative input, one warm timed prediction per model, FP32 detector pipeline. Not directly comparable to batched test forward timings.')
