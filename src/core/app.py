"""Interface Streamlit : modèles entraînés hors ligne."""
import joblib
import pandas as pd
import streamlit as st
import importlib.util
import sys
from pathlib import Path
research = Path(__file__).resolve().parents[1] / 'research'
sys.path[:0] = [str(research / name) for name in ('collection', 'modeles', 'evaluation', 'rapports')]
from chess_project import OUT, MODELS, FEATURES, opening_stats, read_pgn

st.set_page_config(page_title='Chess Opening Advisor', layout='wide')
st.title('Chess Opening Advisor')
st.caption('Explorez les ouvertures et les profils à partir de données historiques. Les associations ne garantissent pas un résultat.')

@st.cache_data
def load_data():
    return pd.read_csv(OUT/'parties_preparees.csv')

@st.cache_resource
def load_model():
    return joblib.load(MODELS/'classification_pipeline.joblib')

def require_chess():
    if importlib.util.find_spec('chess') is None:
        st.error('Cette page est ouverte dans un Python sans python-chess. Arrêtez l’ancien serveur Streamlit, puis lancez lancer_app.cmd et ouvrez la nouvelle adresse affichée dans son terminal.')
        st.caption(f'Python utilisé par ce serveur : {sys.executable}')
        st.stop()

if not (OUT/'parties_preparees.csv').exists():
    st.warning('Exécutez python src/core/chess_project.py pour préparer les données et les modèles.')
    st.stop()
df=load_data()
MAIN_PAGES=['Dashboard','Ouvertures par niveau','Analyse des ouvertures','Profils de joueurs','Recommandations','Importer un PGN']
ANNEX_PAGES=['Annexe – Prédiction du résultat','Annexe – Prédiction de position','Annexe – Reconnaissance ECO']
page=st.sidebar.radio('Navigation', MAIN_PAGES+ANNEX_PAGES)
st.sidebar.caption('Les pages « Annexe » sont des expériences hors du sujet principal (ouvertures × niveau, profils).')
if page=='Dashboard':
    st.caption('Sources : parties Lichess 2026 décodées depuis le format PGN et jeu historique games.csv (2016-2017), nettoyés ensemble.')
    st.dataframe(df.source.value_counts().rename('parties'))
    a,b,c=st.columns(3)
    a.metric('Parties',f'{len(df):,}'); b.metric('Ouvertures',df.opening_family.nunique()); c.metric('Joueurs',len(set(df.white_id)|set(df.black_id)))
    st.subheader('Ouvertures les plus fréquentes'); st.bar_chart(df.opening_family.value_counts().head(12))
    st.write('Résultats observés'); st.dataframe(df.winner.value_counts().rename('parties'))
elif page=='Ouvertures par niveau':
    f=OUT/'ouvertures_par_niveau.csv'
    if not f.exists(): st.warning('Exécutez python src/core/chess_project.py pour produire l’analyse par niveau.'); st.stop()
    table=pd.read_csv(f); summary=pd.read_csv(OUT/'synthese_ouvertures_niveau.csv'); tests=pd.read_csv(OUT/'tests_independance_niveau.csv')
    color=st.radio('Couleur',['white','black'],format_func=lambda x:'Blancs' if x=='white' else 'Noirs',horizontal=True,key='lvl_color')
    level=st.selectbox('Tranche d’Elo du joueur',['<1200','1200-1499','1500-1799','1800-2099','2100+'],index=2)
    st.caption('Surperformance = score moyen (victoire 1, nul 0,5) − score attendu d’après l’écart Elo. Elle corrige la force des adversaires. « Significatif » : q-value de Benjamini-Hochberg < 5 %.')
    view=table[(table.couleur==color)&(table.niveau==level)].sort_values('surperformance_relative',ascending=False)
    if not view.empty and importlib.util.find_spec('chess') is not None:
        import base64, chess, chess.svg
        st.subheader('Voir l’ouverture sur l’échiquier')
        opening=st.selectbox('Ouverture (classées de la meilleure à la moins bonne surperformance relative)',view.ouverture.tolist(),key='lvl_opening')
        games_op=df[df.opening_family==opening]
        typical=games_op.opening_ply.dropna()
        default_n=int(min(max(typical.median() if len(typical) else 6,4),12))
        n_ply=st.slider('Nombre de demi-coups affichés',1,12,default_n,key='lvl_ply')
        prefixes=games_op.moves.dropna().map(lambda m:' '.join(str(m).split()[:n_ply]))
        line=prefixes[prefixes.str.split().str.len()==n_ply].value_counts()
        board=chess.Board(); sans=[]; last=None
        if not line.empty:
            for san in line.index[0].split():
                try: last=board.push_san(san); sans.append(san)
                except ValueError: break
        svg=chess.svg.board(board,lastmove=last,size=380,orientation=chess.WHITE if color=='white' else chess.BLACK)
        left,right=st.columns([1,1.2])
        left.markdown(f'<img src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}" width="380">',unsafe_allow_html=True)
        row=view[view.ouverture==opening].iloc[0]
        moves_txt=' '.join(f'{i//2+1}. {s}' if i%2==0 else s for i,s in enumerate(sans))
        right.markdown(f'**{opening}** — vue des {"Blancs" if color=="white" else "Noirs"}, niveau {level}')
        right.markdown(f'Suite de coups la plus fréquente dans les données : `{moves_txt or "—"}`')
        if not line.empty: right.caption(f'Jouée dans {line.iloc[0]} des {len(games_op)} parties de cette ouverture.')
        a,b,c=right.columns(3)
        a.metric('Parties',int(row.parties)); b.metric('Taux de victoire',f'{row.taux_victoire:.1%}'); c.metric('Score attendu',f'{row.score_attendu:.1%}')
        a,b=right.columns(2)
        a.metric('Surperformance',f'{row.surperformance:+.3f}'); b.metric('Surperf. relative',f'{row.surperformance_relative:+.3f}')
        if row.significatif_5pct: right.success('Écart significatif après correction de Benjamini-Hochberg.')
        else: right.info(f'Écart non significatif après correction (q = {row.q_value_bh:.2f}) : cette ouverture ne fait pas mieux que prévu par l’Elo, de façon fiable.')
        right.caption('Lecture : le score attendu vient de l’écart d’Elo. Une surperformance proche de 0 signifie que le résultat s’explique par le niveau des joueurs, pas par l’ouverture.')
    st.subheader('Meilleures et moins bonnes ouvertures'); st.dataframe(summary[(summary.couleur==color)&(summary.niveau==level)],hide_index=True,width='stretch')
    st.subheader('Toutes les ouvertures (≥ 30 parties)'); st.dataframe(table[(table.couleur==color)&(table.niveau==level)].sort_values('surperformance',ascending=False),hide_index=True,width='stretch')
    st.subheader('Test du khi² ouverture × résultat'); st.dataframe(tests[(tests.couleur==color)],hide_index=True,width='stretch')
    st.warning('Associations observées, pas des effets causaux : cadence, préparation et biais de source ne sont pas contrôlés.')
elif page=='Analyse des ouvertures':
    from phase9_profiles import player_games,aggregate
    elo=st.slider('Elo du joueur',400,3000,1500,50); color=st.radio('Couleur',['white','black'],format_func=lambda x:'Blancs' if x=='white' else 'Noirs',horizontal=True)
    cadence_filter=st.selectbox('Cadence', ['Toutes']+sorted(df.increment_code.dropna().unique()))
    filtered=df if cadence_filter=='Toutes' else df[df.increment_code==cadence_filter]
    games=player_games(filtered);comparables=games[(games.couleur==color)&games.elo.between(elo-200,elo+200)]
    stats=aggregate(comparables,['ouverture','famille']).sort_values('parties',ascending=False)
    st.caption('Joueurs dans une fenêtre de ±200 Elo. Les taux sont descriptifs et ne corrigent pas les différences entre adversaires.')
    st.dataframe(stats, width='stretch',hide_index=True)
    st.caption('IC à 95 % de Wilson pour le taux de victoire ; le taux de nul et les effectifs sont indiqués séparément.')
    st.warning('Les ouvertures avec moins de 30 parties ont des effectifs faibles et leurs taux sont instables.')
elif page=='Annexe – Prédiction du résultat':
    if not (MODELS/'classification_pipeline.joblib').exists(): st.warning('Entraînez d’abord le modèle avec python src/core/chess_project.py.'); st.stop()
    a,b=st.columns(2); white=a.number_input('Elo Blancs',100,3500,1500); black=b.number_input('Elo Noirs',100,3500,1500)
    family=st.selectbox('Ouverture',sorted(df.opening_family.dropna().unique()))
    options=sorted(df.loc[df.opening_family==family,'eco_family'].dropna().unique()); eco=st.selectbox('Famille ECO',options)
    cadence=st.selectbox('Cadence',sorted(df.increment_code.dropna().unique()))
    if st.button('Estimer'):
        row=pd.DataFrame([{'white_rating':white,'black_rating':black,'elo_diff':white-black,'elo_mean':(white+black)/2,'eco_family':eco,'opening_family':family,'increment_code':cadence}])[FEATURES]
        model=load_model(); st.dataframe(pd.DataFrame({'Résultat':model.classes_,'Probabilité estimée':model.predict_proba(row)[0]}),hide_index=True)
        st.warning('Estimations incertaines, non calibrées ; les matchs nuls sont rares. Elles ne constituent pas une garantie.')
elif page=='Annexe – Prédiction de position':
    require_chess()
    import chess
    from position_input import parse_position
    from position_phase3 import ROOT, position_features
    st.subheader('Prédiction depuis une position')
    st.warning('Expérimental : les modèles ont été évalués sur des parties historiques ; le petit contrôle récent ne couvre qu’un seul joueur central. Les probabilités ne sont pas calibrées.')
    horizon=st.selectbox('Moment de la partie', [10,20,30],format_func=lambda n:f'Après {n} coups complets')
    kind=st.radio('Format',['FEN','PGN'],horizontal=True)
    if kind=='FEN': st.caption('La FEN ne conserve pas l’historique des répétitions ; vérifiez que la partie est encore en cours.')
    uploaded=st.file_uploader('Fichier PGN (facultatif)',type=['pgn'],key='position_pgn') if kind=='PGN' else None
    position_text=st.text_area(f'Position {kind}',height=160,help='Pour un PGN, le modèle utilise uniquement les coups jusqu’au moment choisi.')
    a,b=st.columns(2)
    white=a.number_input('Elo Blancs',100,3500,1500,key='pos_white')
    black=b.number_input('Elo Noirs',100,3500,1500,key='pos_black')
    a,b=st.columns(2)
    minutes=a.number_input('Temps initial par joueur (minutes)',0,180,10,key='pos_minutes')
    increment=b.number_input('Incrément (secondes)',0,180,0,key='pos_increment')
    eco=st.selectbox('Famille ECO connue à ce moment',['Inconnu','A','B','C','D','E'],help='Laissez Inconnu si cette information ne vous est pas connue au moment de la position.')
    if st.button('Estimer la position'):
        model_path=ROOT/f'modele_position_{horizon}_coups.joblib'
        if not model_path.exists(): st.error('Modèle de position indisponible. Exécutez position_phase3.py.')
        else:
            try:
                content=uploaded.getvalue().decode('utf-8-sig',errors='replace') if uploaded is not None else position_text
                board=parse_position(content,kind,horizon)
                artifact=joblib.load(model_path)
                record=position_features(board,white,black,eco,minutes*60,increment)
                probs=artifact['pipeline'].predict_proba(pd.DataFrame([record]))[0]
                names=[artifact['classes'][int(i)] for i in artifact['pipeline'].classes_]
                st.dataframe(pd.DataFrame({'Résultat':names,'Probabilité estimée':probs}),hide_index=True)
                st.caption('La partie doit être encore en cours à l’horizon choisi. Ces estimations dépendent de la position et des informations saisies ; elles ne garantissent aucun résultat.')
            except (ValueError,IndexError) as exc: st.error(str(exc))
elif page=='Profils de joueurs':
    players=sorted(set(df.white_id.dropna())|set(df.black_id.dropna())); player=st.selectbox('Joueur',players)
    games=df[(df.white_id==player)|(df.black_id==player)]
    st.write(f'{len(games)} parties observées'); st.dataframe(games.opening_family.value_counts().rename('parties').head(15))
    f=OUT/'clusters_joueurs.csv'
    if f.exists():
        profiles=pd.read_csv(f).set_index('joueur'); means=pd.read_csv(OUT/'caracteristiques_clusters.csv').set_index('cluster')
        if player in profiles.index:
            row=profiles.loc[player]; cluster=int(row['cluster'])
            st.write(f"Groupe {cluster} — {means.loc[cluster,'description']}")
            st.dataframe(row.drop(['cluster']).rename('valeur'))
            st.write('Caractéristiques moyennes du groupe'); st.dataframe(means.drop(columns='description').loc[cluster].rename('moyenne'))
        else: st.info('Ce joueur a moins de cinq parties avec chaque couleur : pas de profil.')
        st.write('Groupes de joueurs'); st.dataframe(means,width='stretch')
        st.caption('Profils fondés sur les proportions de familles ECO jouées avec les Blancs et avec les Noirs. Descriptifs, sans trait psychologique.')
    else: st.info('Les profils sont indisponibles. Exécutez python src/core/chess_project.py.')
elif page=='Importer un PGN':
    require_chess()
    upload=st.file_uploader('Fichier PGN',type=['pgn'])
    if upload:
        parsed=read_pgn(upload.getvalue().decode('utf-8-sig',errors='replace'))
        if parsed.empty: st.warning('Aucune partie détectée.')
        else:
            st.write(f'{len(parsed)} parties ; {int(parsed.valid.sum())} valides selon les contrôles du parseur.')
            st.dataframe(parsed,use_container_width=True)
            st.write('Ouvertures des parties valides'); st.dataframe(parsed.loc[parsed.valid,'opening_name'].fillna('Inconnue').value_counts().rename('parties'))
            st.caption('L’import ne modifie pas les données ou les modèles.')
elif page=='Recommandations':
    from phase9_profiles import player_games
    from phase10_profiles import recommend_conservative
    elo=st.slider('Votre Elo',400,3000,1500,50); color=st.radio('Votre couleur',['white','black'],format_func=lambda x:'Blancs' if x=='white' else 'Noirs',horizontal=True)
    players=['Aucun']+sorted(set(df.white_id.dropna())|set(df.black_id.dropna()))
    player=st.selectbox('Joueur existant (facultatif)',players)
    cadence_filter=st.selectbox('Cadence', ['Toutes']+sorted(df.increment_code.dropna().unique()),key='rec_cadence')
    elo_comparable=elo
    if player!='Aucun':
        g=player_games(df);personal=g[(g.joueur==player)&(g.couleur==color)]
        if not personal.empty:
            median=int(round(personal.elo.median()))
            st.write(f'Elo médian observé pour cette couleur : {median}.')
            if st.checkbox('Utiliser cet Elo observé',value=True):elo_comparable=median
            st.write('Familles favorites',personal.famille.value_counts(normalize=True).rename('proportion'))
    viable=recommend_conservative(df,elo_comparable,color,None if player=='Aucun' else player,cadence_filter).head(10)
    if player!='Aucun' and not viable.empty and not bool(viable.personnalisation_suffisante.iloc[0]):st.info('Moins de cinq parties personnelles pour cette couleur : classement fondé sur les comparables, sans préférence personnalisée.')
    st.write('Au moins 30 parties comparables ; classement prudent tenant compte de la proximité Elo et des habitudes disponibles.')
    if viable.empty: st.info('Pas assez de parties comparables pour recommander une ouverture.')
    else: st.dataframe(viable,width='stretch',hide_index=True)
    st.caption('IC 95 % de Wilson pour le taux brut. Le classement utilise une borne bayésienne pondérée et un petit bonus de préférence ; ce score ne représente pas une probabilité de victoire garantie.')
elif page=='Annexe – Reconnaissance ECO':
    require_chess()
    import json
    from phase9_eco import prefixes_from_text,features
    root=OUT.parent/'experiments/phase9'; manifest_path=root/'modeles_figes.json'
    st.subheader('Famille ECO finale à partir des premiers coups')
    st.caption('Prédiction de la famille finale annotée, distincte de la prédiction du résultat. Un même préfixe peut conduire à plusieurs familles.')
    upload=st.file_uploader('Importer un PGN',type=['pgn'],key='eco_upload')
    text=st.text_area('Ou saisir les premiers coups en notation PGN',value='1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7')
    if not manifest_path.exists():st.warning('Les modèles ECO ne sont pas disponibles.')
    elif st.button('Reconnaître'):
        try:
            meta=json.loads(manifest_path.read_text(encoding='utf-8')); n=meta['horizon']; content=upload.getvalue().decode('utf-8-sig',errors='replace') if upload else text
            prefix=prefixes_from_text(content,n); artifact=joblib.load(root/f"modele_{meta['modele']}_{n}.joblib"); model=artifact['model']; predicted=model.predict(features([prefix],n))[0]
            table=joblib.load(root/f'table_{n}.joblib'); exact=table['map'].get(prefix)
            st.success(f'Famille ECO finale prédite : {predicted} — horizon de {n} demi-coups')
            st.write('Table de correspondance :',exact if exact else 'préfixe inconnu ; aucune correspondance exacte')
            if not exact:
                for h in sorted([x for x in (2,4,6,8,10) if x<n],reverse=True):
                    shorter=' '.join(prefix.split()[:h]);found=joblib.load(root/f'table_{h}.joblib')['map'].get(shorter)
                    if found:
                        st.write(f'Table avec repli sur {h} demi-coups : {found} (diagnostic exploratoire).');break
            st.caption('Les probabilités du modèle ne sont pas calibrées et ne sont pas affichées. Les données proviennent de courts préfixes temporels Lichess ; le modèle peut mémoriser des séquences fréquentes.')
        except (ValueError,IndexError,FileNotFoundError,KeyError) as exc:st.error(f'Impossible de reconnaître cette séquence ou de charger le modèle : {exc}')
