"""AeroPredict AI — POC FD001. Lancer : python -m streamlit run app.py
Option : python app.py --prepare-anomaly (entraîne et sauvegarde Isolation Forest).
Les artefacts doivent provenir du notebook de l'utilisateur, pas d'une source inconnue.
"""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent
SENSOR_UNITS = dict(zip([f'sensor_{i}' for i in range(1, 22)],
    ['°R','°R','°R','°R','psia','psia','psia','rpm','rpm','', 'psia','pps/psi','rpm','rpm','','','','rpm','rpm','lbm/s','lbm/s']))

# 1. Même pipeline de features causales que dans le notebook.
def create_features(df, sensors, window=10):
    data = df.copy().sort_values(['engine_id','cycle']).reset_index(drop=True)
    grouped = data.groupby('engine_id')
    out = {}
    for sensor in sensors:
        out[f'{sensor}_mean'] = grouped[sensor].transform(
            lambda s: s.rolling(window, min_periods=1).mean())
        out[f'{sensor}_std'] = grouped[sensor].transform(
            lambda s: s.rolling(window, min_periods=1).std(ddof=0))
        out[f'{sensor}_trend'] = grouped[sensor].transform(
            lambda s: s.diff().rolling(window-1, min_periods=1).mean()).fillna(0)
    return pd.concat([data, pd.DataFrame(out, index=data.index)], axis=1)

# 2. Contrat de données pour l'inférence. Aucune cible ni feature fournie
# par le CSV n'est acceptée comme entrée du modèle : on les recalcule.
def validate_upload(df, sensors):
    required = ['engine_id','cycle'] + list(sensors)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError('Colonnes manquantes : ' + ', '.join(missing))
    if df.empty:
        raise ValueError('Le fichier est vide.')
    data = df[required].copy()
    for c in required:
        data[c] = pd.to_numeric(data[c], errors='raise')
    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError('Valeurs manquantes ou infinies : nettoyer les données avant inférence.')
    for c in ['engine_id','cycle']:
        if ((data[c] < 1) | (data[c] % 1 != 0)).any():
            raise ValueError(f'{c} doit contenir des entiers strictement positifs.')
        data[c] = data[c].astype('int64')
    if data.duplicated(['engine_id','cycle']).any():
        raise ValueError('Doublons moteur/cycle.')
    data = data.sort_values(['engine_id','cycle']).reset_index(drop=True)
    expected = data.groupby('engine_id').cumcount() + 1
    if not data['cycle'].eq(expected).all():
        raise ValueError('Pour ce POC, chaque historique doit commencer au cycle 1 et être continu.')
    return data

# 3. Module optionnel d'anomalies. Entraînement sur les 20 premiers cycles
# (proxy normal, PAS un étiquetage validé), calibration sur d'autres moteurs.
def prepare_anomaly(root=ROOT):
    from sklearn.ensemble import IsolationForest
    from sklearn.model_selection import GroupShuffleSplit
    root = Path(root)
    bundle = joblib.load(root/'models/rul_model.pkl')
    train = pd.read_csv(root/'data/processed/train_features.csv')
    sensors = list(bundle['selected_sensors'])
    cols = [f'{s}_mean' for s in sensors]
    # À partir du cycle WINDOW, on dispose d'une fenêtre complète.
    start = int(bundle['window'])
    normal = train.loc[train['cycle'].between(start, 20)].copy()
    fit, cal = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
                    .split(normal, groups=normal['engine_id']))
    model = IsolationForest(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(normal.iloc[fit][cols])
    # score_samples est plus faible pour un point atypique : on inverse le signe.
    calibration_scores = -model.score_samples(normal.iloc[cal][cols])
    threshold = float(np.quantile(calibration_scores, .95))
    output = {'model':model, 'features':cols, 'threshold':threshold,
              'window':start, 'selected_sensors':sensors,
              'fit_engines':int(normal.iloc[fit]['engine_id'].nunique()),
              'calibration_engines':int(normal.iloc[cal]['engine_id'].nunique())}
    target = root/'models/anomaly_model.pkl'
    joblib.dump(output, target)
    print(f'Isolation Forest sauvegardé : {target}')
    print(f'Seuil expérimental : {threshold:.4f} | moteurs fit/calibration : '
          f"{output['fit_engines']}/{output['calibration_engines']}")
    return output

# 4. Inférence : le Random Forest est déjà entraîné et sauvegardé.
def predict_new(raw, bundle):
    sensors = list(bundle['selected_sensors'])
    data = validate_upload(raw, sensors)
    data = create_features(data, sensors, int(bundle['window']))
    data['RUL_predicted'] = np.maximum(0.0, bundle['model'].predict(data[bundle['features']]))
    return data


def add_anomaly(data, anomaly):
    data = data.copy()
    if anomaly is not None:
        data['anomaly_score'] = -anomaly['model'].score_samples(data[anomaly['features']])
        # Pas d'alerte sur les fenêtres initiales incomplètes.
        valid = data['cycle'] >= anomaly['window']
        data.loc[~valid, 'anomaly_score'] = np.nan
        data['anomaly_alert'] = valid & (data['anomaly_score'] > anomaly['threshold'])
    return data


def status(rul, threshold, critical=None):
    if critical is None:
        critical = threshold / 2
    if rul <= critical:
        return 'Critique'
    if rul <= threshold:
        return 'Vigilance'
    return 'Hors alerte'

# 5. Interface web Streamlit. Import local : le module peut également
# être importé et testé depuis Jupyter sans démarrer le serveur web.
def main():
    import streamlit as st
    from platform_db import save_predictions
    from train_models import MODEL_NAMES, evaluate
    st.header('AeroPredict AI · Monitoring')
    st.caption('Aircraft Engine Health Monitoring · NASA C-MAPSS FD001 · POC sur données simulées')
    st.caption('Données simulées et seuils expérimentaux ; non destiné aux décisions de maintenance en service.')

    @st.cache_resource
    def load_models(model_key, model_signature, anomaly_signature):
        path = ROOT/'models/rul_model.pkl' if model_key == 'rf' else ROOT/'models/alternatives'/f'{model_key}.pkl'
        model = joblib.load(path)
        path = ROOT/'models/anomaly_model.pkl'
        anomaly = joblib.load(path) if path.exists() else None
        if anomaly is not None and (anomaly['window'] != model['window'] or
                anomaly['selected_sensors'] != list(model['selected_sensors'])):
            raise ValueError('Le modèle d’anomalies ne correspond pas au modèle RUL. Régénérer le fichier.')
        return model, anomaly

    @st.cache_data
    def load_data(signature):
        data = pd.read_csv(ROOT/'data/processed/test_predictions.csv')
        metrics = pd.read_csv(ROOT/'data/processed/validation_metrics.csv')
        return data.sort_values(['engine_id','cycle']), metrics

    try:
        registry = {'rf': ROOT/'models/rul_model.pkl'}
        registry.update({key: ROOT/'models/alternatives'/f'{key}.pkl' for key in MODEL_NAMES if key != 'rf'})
        available = [key for key, path in registry.items() if path.exists()]
        if 'rf' not in available:
            raise ValueError('Modèle Random Forest initial absent.')
        model_key = st.sidebar.selectbox('Modèle de prédiction RUL', available, format_func=lambda k: MODEL_NAMES[k], key='rul_model_selector')
        if len(available) < len(registry):
            st.sidebar.caption('Pour ajouter les modèles : exécuter train_models.py depuis Jupyter.')
        anomaly_path = ROOT/'models/anomaly_model.pkl'
        bundle, anomaly = load_models(model_key, registry[model_key].stat().st_mtime_ns, anomaly_path.stat().st_mtime_ns if anomaly_path.exists() else 0)
        data_paths = [ROOT/'data/processed/test_predictions.csv', ROOT/'data/processed/validation_metrics.csv']
        test, validation = load_data(tuple(p.stat().st_mtime_ns for p in data_paths))
        # Même matrice de features pour tous les modèles. Les anciennes prédictions
        # CSV ne sont jamais réutilisées pour un autre estimateur.
        test = test.copy()
        test['RUL_predicted'] = np.maximum(0.0, bundle['model'].predict(test[bundle['features']]))
        test = add_anomaly(test, anomaly)
        # Les résultats de validation des nouveaux modèles sont enregistrés au fit.
        for key in available:
            if key != 'rf':
                alt = load_models(key, registry[key].stat().st_mtime_ns, anomaly_path.stat().st_mtime_ns if anomaly_path.exists() else 0)[0]
                validation = pd.concat([validation, pd.DataFrame([{'Model':alt['model_name'], **alt['validation_metrics']}])],ignore_index=True)
    except (OSError, KeyError, ValueError) as exc:
        st.error(f'Artefact absent ou incompatible : {exc}')
        st.info('Vérifier la cellule de sauvegarde du notebook, puis relancer Streamlit.')
        st.stop()

    st.markdown(f'**Modèle RUL actif : {MODEL_NAMES[model_key]}**')
    mapping = bundle['sensor_mapping']
    sensors = list(bundle['selected_sensors'])
    def label(s):
        return f'{mapping.get(s,s)} — {s}'
    threshold = st.sidebar.slider('Vigilance RUL (cycles)', 10, 120, 30)
    critical = st.sidebar.slider('Critique RUL (cycles)', 1, threshold-1, min(15, threshold-1))
    st.sidebar.caption('Seuils expérimentaux, réglables indépendamment.')
    st.sidebar.write('Modèle :', bundle['model_name'])
    st.sidebar.write('Fenêtre :', bundle['window'], 'cycles')
    st.sidebar.write('Features :', len(bundle['features']))
    st.sidebar.write('Isolation Forest :', 'actif' if anomaly is not None else 'non configuré')
    if st.sidebar.button('Entraîner Isolation Forest' if anomaly is None else 'Recalibrer Isolation Forest'):
        try:
            with st.spinner('Entraînement et calibration…'):
                prepare_anomaly()
            load_models.clear()
            st.rerun()
        except (OSError, KeyError, ValueError) as exc:
            st.sidebar.error(str(exc))

    # Fonction commune pour les données du test officiel et les CSV importés.
    def engine_panel(data, key, reference=False):
        ids = sorted(data['engine_id'].unique().tolist())
        engine_id = st.selectbox('Moteur', ids, key=f'{key}_id')
        engine = data.loc[data['engine_id'] == engine_id].sort_values('cycle')
        cycles = engine['cycle'].tolist()
        cycle = st.select_slider('Cycle observé', options=cycles,
                                 value=cycles[-1], key=f'{key}_cycle_{engine_id}')
        history = engine.loc[engine['cycle'] <= cycle]
        current = history.iloc[-1]
        rul = float(current['RUL_predicted'])
        a,b,c,d = st.columns(4)
        a.metric('Cycle actuel', int(cycle))
        b.metric('RUL estimé', f'{rul:.1f} cycles')
        c.metric('État RUL', status(rul, threshold, critical))
        if reference:
            d.metric('RUL de référence', f"{current['RUL']:.0f} cycles",
                     delta=f"Erreur : {rul-current['RUL']:+.1f}", delta_color='off')
        else:
            d.metric('RUL de référence', 'Inconnu')
        if cycle < bundle['window']:
            st.info('Historique court : la fenêtre est encore incomplète.')
        fig = go.Figure()
        fig.add_scatter(x=history['cycle'], y=history['RUL_predicted'], name='RUL estimé', mode='lines')
        if reference:
            fig.add_scatter(x=history['cycle'], y=history['RUL'], name='Référence (benchmark)',
                            mode='lines', line=dict(dash='dash'))
        fig.add_hline(y=threshold, line_dash='dot', line_color='#E9A23B', annotation_text='Vigilance')
        fig.add_hline(y=critical, line_dash='dot', line_color='#C73D49', annotation_text='Critique')
        fig.update_layout(title='Pronostic de durée de vie', xaxis_title='Cycle', yaxis_title='RUL (cycles)')
        st.plotly_chart(fig, use_container_width=True)
        sensor = st.selectbox('Capteur à explorer', sensors, format_func=label, key=f'{key}_sensor')
        unit = SENSOR_UNITS.get(sensor,'')
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                subplot_titles=['Mesure brute / moyenne glissante','Écart-type glissant','Tendance moyenne'])
        for col, name, r in [(sensor,'Brut',1),(f'{sensor}_mean','Moyenne',1),
                            (f'{sensor}_std','Écart-type',2),(f'{sensor}_trend','Tendance',3)]:
            fig.add_scatter(x=history['cycle'], y=history[col], mode='lines', name=name, row=r,col=1)
        fig.update_yaxes(title_text=unit or 'Valeur', row=1,col=1)
        fig.update_yaxes(title_text=unit or 'Valeur', row=2,col=1)
        fig.update_yaxes(title_text=f'{unit}/cycle' if unit else 'Variation/cycle', row=3,col=1)
        fig.update_xaxes(title_text='Cycle', row=3,col=1)
        fig.update_layout(height=700, title=label(sensor), margin=dict(t=100, b=55, l=80, r=35), legend=dict(orientation='h', y=-0.14))
        st.plotly_chart(fig, use_container_width=True)
        if anomaly is not None:
            st.subheader('Détection d’anomalies — Isolation Forest')
            score = current['anomaly_score']
            if pd.isna(score):
                st.info('Fenêtre incomplète : aucun score interprété.')
            elif bool(current['anomaly_alert']):
                st.warning(f'Score {score:.3f} : comportement atypique selon la référence expérimentale.')
            else:
                st.info(f'Score {score:.3f} : pas de dépassement du seuil expérimental.')
            fig = px.line(history,x='cycle',y='anomaly_score',title='Score d’atypicité')
            fig.add_hline(y=anomaly['threshold'],line_dash='dash',annotation_text='Seuil de calibration')
            st.plotly_chart(fig,use_container_width=True)
            st.caption('Référence : cycles initiaux supposés normaux. Le score mesure une atypicité, pas une probabilité de panne.')

    fleet, monitor, metrics, upload, anomalies, docs = st.tabs(['Vue flotte','Suivi moteur','Performance & XAI','Importer un CSV','Anomalies','Documentation'])
    with fleet:
        # Dernier point observé de chaque moteur, pas des mesures synchronisées en temps réel.
        last = test.groupby('engine_id').tail(1).copy()
        last['Etat'] = last['RUL_predicted'].map(lambda x:status(x,threshold,critical))
        a,b,c,d = st.columns(4)
        a.metric('Moteurs du test',last['engine_id'].nunique())
        b.metric('RUL moyen',f"{last['RUL_predicted'].mean():.1f} cycles")
        c.metric(f'RUL ≤ {threshold}',int((last['RUL_predicted'] <= threshold).sum()))
        d.metric(f'RUL ≤ {critical}',int((last['RUL_predicted'] <= critical).sum()))
        st.caption('Dernier cycle observé de chaque moteur ; rejeu historique.')
        ncrit = int((last['RUL_predicted'] <= critical).sum())
        nwarn = int(((last['RUL_predicted'] > critical) & (last['RUL_predicted'] <= threshold)).sum())
        counts = pd.DataFrame({'État':['Hors alerte','Vigilance','Critique'], 'Moteurs':[len(last)-ncrit-nwarn,nwarn,ncrit]})
        left,right = st.columns(2)
        histogram = px.histogram(last,x='RUL_predicted',nbins=25,title='Distribution des RUL estimés',labels={'RUL_predicted':'RUL (cycles)'})
        histogram.add_vline(x=threshold,line_dash='dash',line_color='#E9A23B')
        histogram.add_vline(x=critical,line_dash='dash',line_color='#C73D49')
        histogram.update_yaxes(title='Nombre de moteurs')
        left.plotly_chart(histogram,use_container_width=True)
        right.plotly_chart(px.bar(counts,x='État',y='Moteurs',color='État',color_discrete_map={'Hors alerte':'#398477','Vigilance':'#E9A23B','Critique':'#C73D49'},title='Répartition des alertes RUL'),use_container_width=True)
        last = last.sort_values('RUL_predicted')
        cols = ['engine_id','cycle','RUL_predicted','Etat','RUL']
        if anomaly is not None: cols += ['anomaly_score','anomaly_alert']
        st.dataframe(last[cols].round(2),use_container_width=True,hide_index=True)
        st.download_button('Exporter les résultats flotte', last[cols].to_csv(index=False).encode(), f'fleet_predictions_{model_key}.csv','text/csv')
        if st.button('Enregistrer toutes les prédictions du benchmark dans SQLite'):
            try:
                did = save_predictions(f'NASA FD001 — test officiel — {MODEL_NAMES[model_key]}', test.assign(rul_model=MODEL_NAMES[model_key]), 'benchmark')
                st.success(f'Benchmark enregistré · dataset #{did}')
            except Exception as exc:
                st.error(str(exc))
    with monitor:
        engine_panel(test,'test',reference=True)
    with metrics:
        st.subheader('Évaluation officielle — une prédiction par moteur')
        last = test.groupby('engine_id').tail(1)
        m = evaluate(last['RUL'],last['RUL_predicted'])
        a,b,c = st.columns(3)
        a.metric('MAE (cycles)',f"{m['MAE']:.2f}")
        b.metric('RMSE (cycles)',f"{m['RMSE']:.2f}")
        c.metric('R²',f"{m['R2']:.3f}")
        st.dataframe(validation,use_container_width=True,hide_index=True)
        best = validation.loc[validation['RMSE'].idxmin()]
        st.caption(f"Meilleur RMSE de validation : {best['Model']} ({best['RMSE']:.2f} cycles). Le test officiel ne sert pas au choix.")
        st.plotly_chart(px.bar(validation,x='Model',y=['MAE','RMSE'],barmode='group',title='Comparaison en validation (tous les cycles)'),use_container_width=True)
        last = test.groupby('engine_id').tail(1)
        fig = px.scatter(last,x='RUL',y='RUL_predicted',hover_data=['engine_id'],title='Test officiel : RUL réel vs estimé')
        top = max(last['RUL'].max(),last['RUL_predicted'].max())
        fig.add_scatter(x=[0,top],y=[0,top],mode='lines',name='Idéal',line=dict(dash='dash'))
        st.plotly_chart(fig,use_container_width=True)
        error = last['RUL_predicted']-last['RUL']
        st.plotly_chart(px.histogram(error,nbins=20,title='Erreurs signées : positif = surestimation',labels={'value':'Erreur (cycles)'}),use_container_width=True)
        if 'permutation_importance' in bundle:
            imp = pd.Series(bundle['permutation_importance'],name='Importance').rename_axis('Feature').reset_index().nlargest(20,'Importance')
            title = 'Importance par permutation — validation'
            caption = 'Augmentation moyenne du RMSE (cycles) après permutation, sur un échantillon de validation. Modèle avant réentraînement final ; valeurs négatives possibles.'
        else:
            imp = pd.DataFrame({'Feature':bundle['features'],'Importance':bundle['model'].feature_importances_}).nlargest(20,'Importance')
            title = 'Importance native Random Forest'
            caption = 'Réduction d’impureté dans les arbres du modèle final. Échelle différente de la permutation.'
        st.plotly_chart(px.bar(imp.sort_values('Importance'),x='Importance',y='Feature',orientation='h',title=title),use_container_width=True)
        st.caption(caption + ' Ni SHAP ni preuve de causalité. Validation sur tous les cycles, test sur le dernier cycle.')
        st.subheader('Fiabilité des alertes RUL sur le benchmark')
        from sklearn.metrics import confusion_matrix, precision_score, recall_score
        actual = last['RUL'] <= threshold
        predicted = last['RUL_predicted'] <= threshold
        tn, fp, fn, tp = confusion_matrix(actual,predicted,labels=[False,True]).ravel()
        a,b,c,d=st.columns(4)
        a.metric('Alertes correctes',int(tp))
        b.metric('Alertes manquées',int(fn))
        c.metric('Fausses alertes',int(fp))
        d.metric('Non-alertes correctes',int(tn))
        st.write(f'Précision : {precision_score(actual,predicted,zero_division=0):.1%} | Rappel : {recall_score(actual,predicted,zero_division=0):.1%}')
        st.caption('Évaluation descriptive des règles ; les seuils ne doivent pas être optimisés sur le test.')
        bins = pd.cut(last['RUL'],[-np.inf,15,30,60,120,np.inf],labels=['≤ 15','16–30','31–60','61–120','> 120'])
        errors = last.assign(error=error, interval=bins)
        rows=[]
        for name,g in errors.groupby('interval',observed=True):
            rows.append({'RUL référence (cycles)':str(name),'Moteurs':len(g),'MAE':g.error.abs().mean(),'RMSE':np.sqrt((g.error**2).mean()),'Biais signé':g.error.mean()})
        st.dataframe(pd.DataFrame(rows).round(2),hide_index=True,use_container_width=True)
    with upload:
        st.subheader('Inférence sur un nouvel historique compatible FD001')
        st.write('Importer des données avec les mêmes capteurs, unités et conditions que FD001. Un CSV industriel quelconque nécessite un autre adaptateur et une validation.')
        st.code(','.join(['engine_id','cycle']+sensors),language='text')
        # Exemple directement issu du benchmark, sans cible ni prédiction.
        example = test.loc[test['engine_id']==test['engine_id'].iloc[0],['engine_id','cycle']+sensors]
        st.download_button('Télécharger un CSV exemple',example.to_csv(index=False).encode(),'example_FD001.csv','text/csv')
        file = st.file_uploader('Historique de mesures',type=['csv'])
        if file is not None:
            try:
                raw = pd.read_csv(file)
                pred = add_anomaly(predict_new(raw,bundle),anomaly)
                engine_panel(pred,'upload',reference=False)
                export = ['engine_id','cycle','RUL_predicted']
                if anomaly is not None: export += ['anomaly_score','anomaly_alert']
                st.download_button('Exporter les prédictions',pred[export].to_csv(index=False).encode(),f'new_predictions_{model_key}.csv','text/csv')
                if st.button('Enregistrer ces prédictions dans SQLite', disabled=True):
                    did = save_predictions(f'{file.name} — {MODEL_NAMES[model_key]}', pred.assign(rul_model=MODEL_NAMES[model_key]), 'inference')
                    st.success(f'Prédictions enregistrées · dataset #{did}')
            except (ValueError,TypeError,KeyError,pd.errors.ParserError) as exc:
                st.error(f'CSV incompatible : {exc}')

    with anomalies:
        st.subheader('Détection d’anomalies — Isolation Forest')
        if anomaly is None:
            st.info('Activez le modèle avec « Entraîner Isolation Forest » dans le menu latéral.')
        else:
            last_a = test.groupby('engine_id').tail(1).copy()
            valid = last_a['anomaly_score'].notna()
            a,b,c = st.columns(3)
            a.metric('Moteurs évaluables',int(valid.sum()))
            b.metric('Moteurs atypiques',int(last_a['anomaly_alert'].sum()))
            c.metric('Seuil du score',f"{anomaly['threshold']:.3f}")
            st.caption('Calibration : 95e percentile des scores des cycles initiaux de moteurs distincts de ceux utilisés pour entraîner Isolation Forest.')
            st.plotly_chart(px.scatter(last_a[valid],x='RUL_predicted',y='anomaly_score',hover_data=['engine_id'],color='anomaly_alert',title='Pronostic RUL et atypicité',labels={'RUL_predicted':'RUL estimé (cycles)','anomaly_score':'Score d’atypicité'}),use_container_width=True)
            st.dataframe(last_a[['engine_id','cycle','RUL_predicted','anomaly_score','anomaly_alert']].sort_values('anomaly_score',ascending=False).round(3),hide_index=True,use_container_width=True)
            eid=st.selectbox('Moteur à analyser', sorted(test.engine_id.unique()),key='anomaly_engine')
            trace=test.loc[test.engine_id==eid]
            fig=px.line(trace,x='cycle',y='anomaly_score',title=f'Moteur {eid} — évolution du score')
            fig.add_hline(y=anomaly['threshold'],line_dash='dash',annotation_text='Seuil calibré')
            st.plotly_chart(fig,use_container_width=True)
            st.caption('Aucun score interprété avant une fenêtre complète. Les anomalies ne sont pas des pannes annotées.')
    with docs:
        st.subheader('Copilote documentaire')
        st.caption('Le support historique décrit les résultats du Random Forest initial. Pour les autres modèles, consulter Performance & XAI ou les prédictions enregistrées dans SQLite.')
        try:
            from document_search import list_documents, build_index, retrieve, generate_answer
            folder = ROOT/'documents'
            folder.mkdir(exist_ok=True)
            files = list_documents(folder)
            if not files:
                st.info('Ajouter des documents PDF, Markdown ou TXT dans documents/.')
            else:
                # Le cache est invalidé si un fichier est ajouté, supprimé ou modifié.
                signature = tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in files)
                @st.cache_resource
                def index_documents(path, signature):
                    return build_index(Path(path))
                index = index_documents(str(folder), signature)
                st.caption(f'{len(files)} documents · {len(index[0])} passages indexés · TF-IDF')
                with st.expander('Documents disponibles'):
                    for p in files:
                        st.write(p.name)
                if st.session_state.get('doc_signature') != signature:
                    for key in ('doc_hits', 'doc_query', 'doc_answer'):
                        st.session_state.pop(key, None)
                    st.session_state['doc_signature'] = signature
                with st.form('doc_search_form'):
                    question = st.text_input('Question', value='Quel est le RMSE de notre modèle ?')
                    submitted = st.form_submit_button('Rechercher les passages')
                if submitted:
                    st.session_state['doc_hits'] = retrieve(index, question) if question.strip() else []
                    st.session_state['doc_query'] = question
                    st.session_state.pop('doc_answer', None)
                hits = st.session_state.get('doc_hits', [])
                if 'doc_hits' in st.session_state:
                    if not hits:
                        st.info('Aucun passage trouvé. Reformuler avec les termes techniques du corpus.')
                    else:
                        st.success(f'{len(hits)} passages trouvés')
                        st.caption('Question recherchée : ' + st.session_state['doc_query'])
                        for i, hit in enumerate(hits, 1):
                            with st.expander(f"[S{i}] {hit['source']} — {hit['section']} · similarité {hit['score']:.2f}", expanded=True):
                                st.write(hit['text'])
                st.markdown('### Synthèse avec le LLM local')
                model = st.text_input('Modèle Ollama', value='llama3.2')
                if st.button('Générer la réponse', disabled=True):
                    st.session_state.pop('doc_answer', None)
                    try:
                        import json
                        from urllib.request import urlopen
                        with urlopen('http://127.0.0.1:11434/api/tags', timeout=3) as response:
                            installed = [m['name'] for m in json.load(response).get('models', [])]
                        requested = model.strip()
                        if not requested:
                            st.warning('Indiquer un nom de modèle.')
                        elif requested not in installed and requested + ':latest' not in installed:
                            st.warning('Modèle absent. Exécuter ollama pull ' + requested + ' dans PowerShell.')
                        else:
                            with st.spinner('Génération de la réponse à partir des passages...'):
                                st.session_state['doc_answer'] = generate_answer(st.session_state['doc_query'], hits, requested)
                    except Exception as exc:
                        st.warning(f'Ollama indisponible ou erreur de génération : {exc}. Les passages restent accessibles.')
                if 'doc_answer' in st.session_state:
                    st.markdown(st.session_state['doc_answer'])
                    st.caption('Vérifier la réponse et ses citations dans les passages ci-dessus.')
        except ImportError:
            st.info('Copier document_search.py à la racine et installer pypdf.')
        except Exception as exc:
            st.error(f'Erreur de recherche documentaire : {exc}')

if __name__ == '__main__':
    if '--prepare-anomaly' in sys.argv:
        prepare_anomaly()
    else:
        import streamlit as st
        st.set_page_config(page_title='AeroPredict AI', layout='wide')
        main()
