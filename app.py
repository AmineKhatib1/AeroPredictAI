"""Predictive Intelligence Platform — point d'entrée Streamlit."""
from pathlib import Path
import base64
import pandas as pd
from platform_db import DB_PATH, init_db, list_datasets, priority_engines, dataset_profile
from exploration import render_explorer
from agents import ask_agent, search_documents
# Compatibilité avec l'API FastAPI existante.
from aero_dashboard import ROOT, predict_new, add_anomaly, prepare_anomaly

SECTORS={
 'aero':('Aéronautique','Turboréacteurs, systèmes embarqués et suivi de flotte','AeroPredict AI · NASA FD001'),
 'rail':('Ferroviaire','Traction, compresseurs et roulements','Espace de recherche'),
 'industry':('Industrie manufacturière','Machines, convoyeurs et procédés','Espace de recherche'),
 'energy':('Énergie','Turbines, générateurs et éoliennes','Espace de recherche')}


def navigate(page):
    st.query_params['view']=page
    st.rerun()


def image_card(asset, page, title, caption):
    # Images embarquées : la navigation ne dépend pas d'un site externe.
    raw=base64.b64encode((ROOT/'assets'/f'{asset}.png').read_bytes()).decode()
    st.markdown(f'<a href="?view={page}" target="_self" title="{title}"><img src="data:image/png;base64,{raw}" alt="{title}" style="width:100%;border-radius:14px;display:block"></a>',unsafe_allow_html=True)
    st.subheader(title)
    st.caption(caption)
    if st.button('Ouvrir →',key='open_'+page,use_container_width=True): navigate(page)


def assistant(sector, prefix):
    st.header('Expert IA global' if sector is None else 'Expert IA · '+SECTORS[sector][0])
    st.caption('Copilote expérimental · recherche documentaire et outils SQL en lecture seule · Ollama local')
    question=st.text_area('Question',key=prefix+'question',placeholder='Quels datasets sont disponibles ?')
    model=st.text_input('Modèle Ollama compatible outils',value='llama3.2',key=prefix+'model')
    if st.button('Interroger l’expert',key=prefix+'ask',disabled=True):
        st.session_state.pop(prefix+'answer',None)
        try:
            with st.spinner('Recherche et appels d’outils…'):
                st.session_state[prefix+'answer']=ask_agent(question,sector,ROOT/'documents',DB_PATH,model.strip())
        except Exception as exc: st.error(f'Agent indisponible : {exc}. Les outils directs ci-dessous restent accessibles.')
    if prefix+'answer' in st.session_state:
        answer,trace=st.session_state[prefix+'answer']
        st.markdown(answer or 'Aucune réponse textuelle générée.')
        with st.expander(f'Appels d’outils exécutés ({len(trace)})'):
            st.json(trace)
    st.divider()
    st.subheader('Accès direct aux données — sans LLM')
    entries=list_datasets(sector)
    if entries:
        st.dataframe(pd.DataFrame(entries),hide_index=True,use_container_width=True)
        chosen=st.selectbox('Dataset enregistré',entries,format_func=lambda x:f"#{x['id']} · {x['name']}",key=prefix+'chosen')
        if chosen['kind']=='exploration': st.json(dataset_profile(chosen['id'],sector))
        if chosen['kind'] in ('benchmark','inference'):
            st.dataframe(pd.DataFrame(priority_engines(5,chosen['id'],sector).get('engines',[])),hide_index=True,use_container_width=True)
    else: st.info('Aucun dataset enregistré dans ce périmètre.')
    if st.button('Rechercher uniquement dans les documents',key=prefix+'retrieve',disabled=not question.strip()):
        st.session_state.pop(prefix+'hits',None)
        try: st.session_state[prefix+'hits']=search_documents(question,ROOT/'documents',sector)
        except Exception as exc: st.error(str(exc))
    if prefix+'hits' in st.session_state:
        hits=st.session_state[prefix+'hits']
        if not hits: st.info('Aucun passage correspondant.')
        for h in hits:
            with st.expander(f"{h['source']} · {h['section']} · {h['score']:.2f}"): st.write(h['text'])


def home():
    st.markdown('''<div class="hero"><div class="eyebrow">INDUSTRIAL ASSET INTELLIGENCE / RESEARCH PLATFORM</div><h1>Predictive Intelligence Platform</h1><p>Maintenance prédictive multisectorielle · Analyse des données · Experts IA</p></div>''',unsafe_allow_html=True)
    st.subheader('Choisir un secteur')
    for group in [('aero','rail'),('industry','energy')]:
        for col,key in zip(st.columns(2),group):
            with col:
                title,desc,state=SECTORS[key]
                image_card(key,key,title,desc+' · '+state)
    st.divider()
    if st.button('Expert IA global · tous les secteurs',use_container_width=True): navigate('expert')
    st.caption('Prototype local de recherche · Les modèles et seuils doivent être validés par domaine.')


def sector_page(sector):
    name,desc,_=SECTORS[sector]
    st.title(name); st.caption(desc)
    projects,explore,expert=st.tabs(['Projets','Explorer un dataset','Expert IA'])
    with projects:
        if sector=='aero':
            left,right=st.columns([1.25,1])
            with left: image_card('engine','aeropredict','AeroPredict AI','NASA C-MAPSS FD001 · RUL, anomalies et XAI')
            with right:
                st.subheader('Surveillance de turboréacteurs')
                st.write('Premier projet : estimation de la durée de vie restante par Random Forest, détection d’atypicité par Isolation Forest et copilote documentaire.')
                st.caption('Données simulées NASA ; résultats expérimentaux.')
            st.markdown('**Autres projets envisagés** : FD002–FD004, N-CMAPSS. Aucun modèle additionnel entraîné.')
        else:
            st.image(str(ROOT/'assets'/f'{sector}.png'),use_column_width=True)
            st.info('Aucun projet prédictif entraîné pour ce secteur. L’exploration CSV et l’expert sont disponibles.')
        st.markdown('**Analyses sauvegardées**')
        entries=list_datasets(sector)
        if entries: st.dataframe(pd.DataFrame(entries),hide_index=True,use_container_width=True)
        else: st.caption('Aucune analyse enregistrée.')
    with explore: render_explorer(st,sector,DB_PATH,sector+'_explore_')
    with expert: assistant(sector,sector+'_agent_')


def main():
    global st
    import streamlit as st
    st.set_page_config(page_title='Predictive Intelligence Platform',page_icon='⚙️',layout='wide')
    st.markdown('''<style>.hero{background:linear-gradient(115deg,#102538,#163c4c);padding:30px 32px;border-radius:16px;color:#eff8ff;margin-bottom:26px}.hero h1{color:#fff;font-size:clamp(28px,4vw,48px);margin:7px 0}.hero p{color:#b4d2de;margin:0;font-size:17px}.eyebrow{font-size:11px;letter-spacing:2px;color:#71c7cc;font-weight:700}</style>''',unsafe_allow_html=True)
    try: init_db()
    except Exception as exc: st.error(f'Base locale indisponible : {exc}'); st.stop()
    page=st.query_params.get('view','home')
    st.sidebar.caption('PIP / ESPACES DE TRAVAIL')
    if st.sidebar.button('⌂ Accueil',use_container_width=True): navigate('home')
    for key,(name,_,_) in SECTORS.items():
        if st.sidebar.button(name,key='nav_'+key,use_container_width=True): navigate(key)
    if st.sidebar.button('Expert IA global',key='nav_expert',use_container_width=True): navigate('expert')
    st.sidebar.caption('Stockage local : data/platform.db')
    if page=='aeropredict':
        if st.button('← Retour à l’aéronautique'): navigate('aero')
        from aero_dashboard import main as aero_main
        aero_main()
    elif page in SECTORS: sector_page(page)
    elif page=='expert': assistant(None,'global_agent_')
    else: home()

if __name__=='__main__':
    import sys
    if '--prepare-anomaly' in sys.argv: prepare_anomaly()
    else: main()
