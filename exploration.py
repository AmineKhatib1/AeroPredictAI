"""Exploration de CSV hétérogènes, sans hypothèse de modèle ni de cible."""
import io
import json
import numpy as np
import pandas as pd
import plotly.express as px
from platform_db import save_analysis

MAX_BYTES=20*1024*1024

def read_csv_bytes(content):
    if len(content)>MAX_BYTES: raise ValueError('Fichier limité à 20 Mo pour ce POC.')
    # Détection du séparateur ; encodage UTF-8 ou Windows occidental.
    for encoding in ('utf-8-sig','cp1252'):
        try:
            frame=pd.read_csv(io.BytesIO(content),sep=None,engine='python',encoding=encoding)
            if frame.empty: raise ValueError('CSV vide.')
            if len(frame.columns)>150: raise ValueError('150 colonnes maximum pour ce POC.')
            return frame
        except UnicodeDecodeError: continue
    raise ValueError('Encodage non reconnu.')

def profile_frame(df, asset=None, time=None, sensors=(), time_type='numeric', units=None):
    # Les métadonnées métier sont déclarées, jamais déduites comme des faits.
    sensors=list(sensors)
    numeric=df.select_dtypes(include='number').replace([np.inf,-np.inf],np.nan)
    summary={'rows':len(df),'columns':len(df.columns),'missing_values':int(df.isna().sum().sum()),
        'duplicate_rows':int(df.duplicated().sum()),'constant_columns':[c for c in df if df[c].nunique(dropna=True)<=1],
        'asset_column':asset,'time_column':time,'time_type':time_type,'sensors':sensors,'units':units or {},
        'column_details':[{'column':c,'dtype':str(df[c].dtype),'missing':int(df[c].isna().sum()),'distinct':int(df[c].nunique())} for c in df]}
    if sensors:
        summary['statistics']=json.loads(numeric[sensors].describe().to_json())
    if asset: summary['asset_count']=int(df[asset].nunique())
    if time:
        t=parse_time(df[time],time_type)
        summary['invalid_time_values']=int(t.isna().sum())
        keys=pd.DataFrame({'time':t,'asset':df[asset] if asset else 'all'})
        summary['duplicate_asset_time']=int(keys.dropna().duplicated().sum())
    return summary

def parse_time(series, time_type):
    if time_type=='datetime': return pd.to_datetime(series,errors='coerce',utc=True)
    return pd.to_numeric(series,errors='coerce').replace([np.inf,-np.inf],np.nan)

def render_explorer(st, sector, db_path, prefix):
    st.header('Exploration adaptative des données')
    st.caption('Profilage statistique de CSV variés. Le choix du sens physique, des unités et de la cible reste métier.')
    file=st.file_uploader('Importer un CSV (20 Mo maximum)',type=['csv'],key=prefix+'file')
    if file is None: return
    try: df=read_csv_bytes(file.getvalue())
    except Exception as exc: st.error(str(exc)); return
    st.dataframe(df.head(30),use_container_width=True)
    cols=list(df.columns)
    nums=list(df.select_dtypes(include='number').columns)
    a,b=st.columns(2)
    asset=a.selectbox('Identifiant équipement (facultatif)',[None]+cols,key=prefix+'asset',format_func=lambda x:x or 'Non renseigné')
    time=b.selectbox('Colonne temps / cycle (facultatif)',[None]+[c for c in cols if c!=asset],key=prefix+'time',format_func=lambda x:x or 'Non renseignée')
    time_type='numeric'
    if time: time_type=st.radio('Nature du temps',['numeric','datetime'],format_func=lambda x:'Cycle / temps numérique' if x=='numeric' else 'Date / heure',horizontal=True,key=prefix+'tt')
    candidates=[c for c in nums if c not in (asset,time)]
    sensors=st.multiselect('Mesures numériques à analyser (exclure les labels et identifiants)',candidates,default=candidates[:min(6,len(candidates))],key=prefix+'sensors')
    unit=st.text_input('Unités et contexte métier (facultatif)',key=prefix+'units',placeholder='Ex. pression en bar, température en °C, régime nominal…')
    profile=profile_frame(df,asset,time,sensors,time_type,{'notes':unit})
    a,b,c,d=st.columns(4)
    a.metric('Observations',profile['rows']); b.metric('Variables',profile['columns']); c.metric('Valeurs manquantes',profile['missing_values']); d.metric('Doublons',profile['duplicate_rows'])
    st.dataframe(pd.DataFrame(profile['column_details']),use_container_width=True,hide_index=True)
    if profile['constant_columns']: st.info('Colonnes constantes ou vides : '+', '.join(profile['constant_columns']))
    if time: st.caption(f"Temps invalides : {profile['invalid_time_values']} · doublons équipement/temps : {profile['duplicate_asset_time']}")
    if sensors:
        numeric=df[sensors].replace([np.inf,-np.inf],np.nan)
        st.dataframe(numeric.describe().T,use_container_width=True)
        sensor=st.selectbox('Variable à visualiser',sensors,key=prefix+'plot_sensor')
        sub=df.copy()
        if asset:
            options=sub[asset].dropna().unique().tolist()
            if options:
                selected=st.selectbox('Équipement',options,key=prefix+'plot_asset')
                sub=sub.loc[sub[asset]==selected].copy()
            else: sub=sub.iloc[0:0]
        if time:
            sub['_time_parsed']=parse_time(sub[time],time_type)
            sub=sub.dropna(subset=['_time_parsed']).sort_values('_time_parsed')
            if sub.empty: st.warning('Aucun temps valide pour cet équipement.')
            elif sub['_time_parsed'].duplicated().any(): st.warning('Temps dupliqués : définir une règle d’agrégation avant les features temporelles.')
            else:
                # Fenêtre en observations ; aucune conversion en durée sans fréquence connue.
                window=st.slider('Fenêtre glissante (observations)',2,100,10,key=prefix+'window')
                sub['_rolling_mean']=sub[sensor].rolling(window,min_periods=1).mean()
                fig=px.line(sub,x='_time_parsed',y=[sensor,'_rolling_mean'],labels={'_time_parsed':time,'value':'Valeur','variable':'Signal'},title='Signal et moyenne glissante')
                st.plotly_chart(fig,use_container_width=True)
        else: st.plotly_chart(px.histogram(sub,x=sensor,title='Distribution de la mesure'),use_container_width=True)
        if len(sensors)>1:
            import plotly.graph_objects as go
            corr=numeric.corr()
            st.plotly_chart(go.Figure(go.Heatmap(z=corr.values,x=corr.columns,y=corr.index,zmin=-1,zmax=1,colorscale='RdBu',reversescale=True)),use_container_width=True)
    st.caption('Aucun RUL ni diagnostic généré automatiquement. Un modèle exige des données compatibles et un protocole de validation.')
    if st.button('Enregistrer le dataset et son analyse',key=prefix+'save', disabled=True):
        try:
            did=save_analysis(sector,file.name,df,profile,db_path)
            st.success(f'Analyse enregistrée · dataset #{did}')
        except Exception as exc: st.error(str(exc))
