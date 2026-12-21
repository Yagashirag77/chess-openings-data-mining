"""Create a read-only KDD notebook of the executed phase 9 artifacts."""
import nbformat as n
from pathlib import Path
m=n.v4.new_markdown_cell;c=n.v4.new_code_cell
cells=[
m('# Phase 9 — ouvertures et profils de joueurs\n\nKDD : compréhension, sélection, prétraitement, transformation, fouille, évaluation. La famille ECO finale est une tâche distincte de la prédiction du résultat de la partie. Les associations de résultats ne sont pas causales.'),
c("from pathlib import Path\nimport json, pandas as pd\nfrom IPython.display import display\nR=Path('experiments/phase9')\nprint((R/'PROTOCOLE.md').read_text(encoding='utf-8'))"),
m('## Sélection et qualité\nLes trois préfixes mensuels proviennent de quelques minutes seulement. Les IDs identiques, ECO invalides, parties invalides ou trop courtes sont exclus ; le découpage est chronologique et la cible ne figure pas dans les variables. Les anciennes expériences ont déjà exploité ces fichiers : le test est inédit par partie pour cette tâche, pas une source entièrement nouvelle.'),
c("audit=json.loads((R/'audit_eco.json').read_text(encoding='utf-8'))\ndisplay(pd.DataFrame({k:v for k,v in audit.items() if k in ['08','09','10']}).T)\ndisplay(pd.DataFrame(audit['consistency_train']).T)"),
m('## Classification et validation\nLes mouvements sont encodés par rang dans un pipeline One-Hot ajusté sur août. Dummy, table et classifieurs sont comparés sur validation ; le F1 macro choisit modèle et horizon avant le test. Les préfixes inconnus forment un sous-ensemble du test, pas un second échantillon indépendant.'),
c("val=pd.read_csv(R/'validation_eco.csv'); display(val.sort_values(['f1_macro','accuracy'],ascending=False).head(10)); print((R/'modeles_figes.json').read_text(encoding='utf-8')[:350])"),
c("test=pd.read_csv(R/'resultats_test_eco.csv'); display(test[test.population.eq('toutes')][['horizon','modele','n','accuracy','f1_macro','prefixes_connus']]); display(test[(test.horizon==10)&(test.modele=='logistique')]); display(pd.read_csv(R/'classes_eco.csv').query(\"horizon==10 and modele=='logistique' and population=='toutes'\"))"),
m('La table exacte utilise la classe majoritaire du préfixe, avec repli sur la classe globale. Le diagnostic suivant, ajouté après consultation du test, utilise successivement des préfixes plus courts : il est exploratoire et ne sélectionne aucun modèle.'),
c("display(pd.read_csv(R/'regle_repli_exploratoire.csv').query('horizon==10'))"),
m('## Ouvertures selon Elo et couleur\nLes taux de victoire et intervalles de Wilson sont descriptifs. La cadence, les adversaires et la différence Elo influencent les résultats. Un petit effectif rend les classements instables.'),
c("stats=pd.read_csv(R/'familles_elo.csv'); display(stats.sort_values('parties',ascending=False).head(15)); top=pd.read_csv(R/'top_ouvertures.csv'); display(top.sort_values('parties',ascending=False).head(12))"),
m('## Profils de joueurs\nLes variables sont les proportions ECO séparées par couleur et leur diversité. Comparaison K-Means et agglomératif, silhouette et stabilité par ARI sur deux sous-échantillons à 80 %. Ces mesures ne décrivent aucun trait psychologique.'),
c("clusters=pd.read_csv(R/'comparaison_clusters.csv'); display(clusters.sort_values('silhouette',ascending=False)); display(pd.read_csv(R/'caracteristiques_clusters.csv'))"),
m('## Recommandations\nComparables : même couleur, Elo à ±200 et cadence facultative. Au moins 30 observations ; score lissé vers la moyenne du groupe et intervalle de Wilson du taux brut. Les habitudes du joueur influencent le classement. La stabilité entre deux moitiés temporelles est présentée ci-dessous.'),
c("from phase9_profiles import recommend\ndf=pd.read_csv('outputs/parties_preparees.csv')\ndisplay(recommend(df,1600,'white').head(10)); display(pd.read_csv(R/'stabilite_recommandations.csv'))"),
m('## Limites\nLe test ne prouve pas la représentativité de Lichess, ni la performance sur une autre source de labels ECO. Les probabilités ECO ne sont pas calibrées. Les anciens résultats de prédiction du résultat restent séparés. Reproduire : `python phase9_eco.py build_dataset`, `python phase9_eco.py classify`, puis `python phase9_eco.py test` dans un nouveau dossier après avoir fixé le protocole ; les protections empêchent de reconsommer ici le même test.')]
nb=n.v4.new_notebook(cells=cells);nb.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}
n.write(nb,Path('Chess_Phase9.ipynb'))
