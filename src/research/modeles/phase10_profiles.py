"""Profile comparison and conservative recommendations, no online fitting."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import json
import joblib
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import silhouette_score,calinski_harabasz_score,davies_bouldin_score,adjusted_rand_score
from phase9_profiles import player_games,feature_profiles,make_model,aggregate,recommend,load_historical
from chess_project import BASE,OUT
ROOT=BASE/'experiments/phase10'

def representation(g,minimum,kind):
    separate,counts=feature_profiles(g,minimum)
    eco=pd.crosstab(g.joueur,g.famille).reindex(index=separate.index,columns=list('ABCDE'),fill_value=0)
    global_p=eco.div(eco.sum(axis=1),axis=0).fillna(0)
    global_p.columns=['global_'+x for x in 'ABCDE']
    global_div=-(global_p.where(global_p>0,1)*np.log(global_p.where(global_p>0,1))).sum(axis=1)/np.log(5)
    cols=[f'{side}_{x}' for side in ['white','black'] for x in 'ABCDE']
    if kind=='global': X=global_p/np.sqrt(5)
    elif kind=='couleurs':X=separate[cols]/np.sqrt(10)
    elif kind=='diversite':X=pd.concat([global_p/np.sqrt(5),global_div.rename('diversite')],axis=1)
    elif kind=='pondere':X=pd.concat([separate[cols]*(.7/np.sqrt(10)),separate[['white_diversite','black_diversite']]*(.3/np.sqrt(2))],axis=1)
    else:raise ValueError(kind)
    return X,counts,separate

def run_clustering():
    df=load_historical();g=player_games(df);rows=[];candidates=[]
    for minimum in (5,10,20):
        for kind in ('global','couleurs','diversite','pondere'):
            X,counts,original=representation(g,minimum,kind); Z=X.to_numpy();n=len(X)
            for k in (2,3,4):
                for algo in ('KMeans','Agglomerative'):
                    labels=make_model(algo,k).fit_predict(Z)
                    # Same random subsets for each configuration, enabling a fair stability comparison.
                    rng=np.random.RandomState(42);a=np.sort(rng.choice(n,int(.8*n),False));b=np.sort(rng.choice(n,int(.8*n),False));_,ia,ib=np.intersect1d(a,b,return_indices=True)
                    ari=adjusted_rand_score(make_model(algo,k).fit_predict(Z[a])[ia],make_model(algo,k).fit_predict(Z[b])[ib]);sil=silhouette_score(Z,labels)
                    sizes=np.bincount(labels);row={'representation':kind,'seuil':minimum,'modele':algo,'k':k,'joueurs':n,'silhouette':sil,'calinski_harabasz':calinski_harabasz_score(Z,labels),'davies_bouldin':davies_bouldin_score(Z,labels),'ari':ari,'taille_min':int(sizes.min()),'tailles':json.dumps(sizes.tolist()),'compromis':sil*ari*np.sqrt(n)};rows.append(row)
                    if algo=='KMeans' and minimum in (5,10) and k<=3 and ari>=.7 and sizes.min()>=.05*n:candidates.append((row['compromis'],row,original.copy(),counts.copy(),labels.copy()))
        print('Clustering seuil',minimum,'terminé',flush=True)
    pd.DataFrame(rows).to_csv(ROOT/'comparaison_clustering.csv',index=False)
    if not candidates:raise ValueError('Aucune configuration admissible')
    _,choice,profiles,counts,labels=max(candidates,key=lambda x:x[0]);profiles['cluster']=labels;profiles['parties']=counts
    desc=g.groupby('joueur').agg(elo_moyen=('elo','mean'),cadence_preferee=('cadence',lambda x:x.mode().iloc[0] if not x.mode().empty else '?'))
    profiles=profiles.join(desc);profiles.to_csv(ROOT/'profils_joueurs.csv',index_label='joueur')
    numeric=profiles.select_dtypes(include=np.number).groupby(profiles.cluster).mean();numeric.insert(0,'joueurs',profiles.groupby('cluster').size());numeric.to_csv(ROOT/'caracteristiques_clusters.csv')
    profiles.groupby(['cluster','cadence_preferee']).size().rename('joueurs').to_csv(ROOT/'cadences_clusters.csv')
    (ROOT/'choix_clustering.json').write_text(json.dumps(choice,indent=2),encoding='utf-8');print('Choix',choice,flush=True)
    selected,_,_=representation(g,int(choice['seuil']),choice['representation'])
    model=make_model('KMeans',int(choice['k'])).fit(selected.to_numpy())
    if not np.array_equal(model.labels_,labels):raise ValueError('Reconstruction du modèle de profils incohérente')
    joblib.dump({'model':model,'representation':choice['representation'],'seuil':choice['seuil'],'features':list(selected.columns)},ROOT/'clustering_selectionne.joblib')

def recommend_conservative(df,elo,color,player=None,cadence=None,min_games=30):
    if color not in ('white','black') or not np.isfinite(elo) or min_games<1:raise ValueError('Paramètres invalides')
    required={'white_id','black_id','white_rating','black_rating','eco_family','opening_family','increment_code','winner','id','created_at'}
    if not required.issubset(df.columns):return pd.DataFrame()
    g=player_games(df);subset=g[(g.couleur==color)&g.elo.between(elo-200,elo+200)].copy()
    if cadence and cadence!='Toutes':subset=subset[subset.cadence==cadence]
    if subset.empty:return pd.DataFrame()
    subset['weight']=np.maximum(.1,1-(subset.elo-elo).abs()/220);subset['won']=(subset.resultat=='victoire').astype(float)
    prior=np.average(subset.won,weights=subset.weight);rows=[]
    personal=g[(g.joueur==player)&(g.couleur==color)] if player else g.iloc[:0]
    habits=personal.famille.value_counts(normalize=True);own=personal.ouverture.value_counts();pw=personal[personal.resultat=='victoire'].ouverture.value_counts()
    for (opening,family),part in subset.groupby(['ouverture','famille'],dropna=False):
        if pd.isna(opening) or pd.isna(family) or len(part)<min_games:continue
        n=len(part);w=part.weight.to_numpy();n_eff=w.sum()**2/(w*w).sum();p=np.average(part.won,weights=w);wins=int(part.won.sum()); draws=int((part.resultat=='nul').sum())
        alpha=20*prior+p*n_eff; b=20*(1-prior)+(1-p)*n_eff
        lower=float(beta.ppf(.05,alpha,b)) if alpha>0 and b>0 else 0.
        interval=aggregate(part,['ouverture','famille']).iloc[0];own_n=int(own.get(opening,0));fraction=float(habits.get(family,0));own_win=int(pw.get(opening,0))
        personal_ok=len(personal)>=5;bonus=.02*fraction if personal_ok else 0
        rows.append({'ouverture':opening,'famille':family,'parties':n,'victoires':wins,'nuls':draws,'taux_victoire':wins/n,'taux_nul':draws/n,
                     'ic95_bas':interval.ic95_bas,'ic95_haut':interval.ic95_haut,'effectif_pondere':n_eff,'taux_lisse':alpha/(alpha+b),'borne_bayes_5pct':lower,
                     'parties_joueur':own_n,'taux_victoire_joueur':own_win/own_n if own_n else np.nan,'habitude_famille':fraction,'personnalisation_suffisante':personal_ok,
                     'score_classement':lower+bonus,'explication':f'{n} parties comparables ; {own_n} personnelles ; borne prudente et préférence ECO observée.'})
    if not rows:return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(['score_classement','parties'],ascending=False).reset_index(drop=True)

def stability():
    df=load_historical()
    # Quarts temporels du seul CSV historique (les PGN 2026 couvrent quelques minutes par mois).
    # created_at y est arrondi (~2,8 h) : les bornes suivent les horodatages uniques pour ne jamais couper des ex aequo.
    if 'source' in df:df=df[df.source.astype(str).str.startswith('csv')]
    df=df.sort_values('created_at');stamps=np.sort(df.created_at.unique());cuts=[stamps[int(q*len(stamps))] for q in (.25,.5,.75)]
    t=df.created_at.to_numpy();parts=[df[t<cuts[0]],df[(t>=cuts[0])&(t<cuts[1])],df[(t>=cuts[1])&(t<cuts[2])],df[t>=cuts[2]]];rows=[]
    for threshold in (20,30,50):
        for color in ('white','black'):
            for elo in (1200,1600,2000):
                for period in range(3):
                    for name,fn in [('phase9',recommend),('borne_ponderee',recommend_conservative)]:
                        x=fn(parts[period],elo,color,min_games=threshold).head(5);y=fn(parts[period+1],elo,color,min_games=threshold).head(5)
                        left=set(zip(x.ouverture,x.famille)) if not x.empty else set();right=set(zip(y.ouverture,y.famille)) if not y.empty else set();common=left&right
                        delta=np.mean([abs(float(x.set_index(['ouverture','famille']).loc[o,'taux_lisse'])-float(y.set_index(['ouverture','famille']).loc[o,'taux_lisse'])) for o in common]) if common else np.nan
                        rows.append({'methode':name,'min_parties':threshold,'couleur':color,'elo':elo,'periode':period+1,'n1':len(left),'n2':len(right),'overlap5':len(common)/5,'jaccard5':len(common)/len(left|right) if left|right else np.nan,'variation_taux_lisse':delta})
    pd.DataFrame(rows).to_csv(ROOT/'stabilite_recommandations.csv',index=False)

if __name__=='__main__':run_clustering();stability()
