"""Rapport PDF de présentation — Équipe 02. Usage : python make_pdf.py <dossier_projet> <dossier_images>"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle,
                                Image, PageBreak, KeepTogether, NextPageTemplate)

ROOT = Path(sys.argv[1]); IMG = Path(sys.argv[2]); IMG.mkdir(parents=True, exist_ok=True)
OUT = ROOT / 'outputs'
FONTS = Path('C:/Windows/Fonts')
pdfmetrics.registerFont(TTFont('Body', str(FONTS / 'calibri.ttf')))
pdfmetrics.registerFont(TTFont('Body-Bold', str(FONTS / 'calibrib.ttf')))
pdfmetrics.registerFont(TTFont('Body-Italic', str(FONTS / ('calibrii.ttf' if (FONTS / 'calibrii.ttf').exists() else 'calibri.ttf'))))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily('Body', normal='Body', bold='Body-Bold', italic='Body-Italic', boldItalic='Body-Bold')

NAVY = colors.HexColor('#1F3A5F'); ACCENT = colors.HexColor('#2E86AB'); LIGHT = colors.HexColor('#EAF2F8')
GREEN = colors.HexColor('#E8F5E9'); GREENB = colors.HexColor('#2E7D32'); ORANGE = colors.HexColor('#FFF4E5'); ORANGEB = colors.HexColor('#E67E22')
GREY = colors.HexColor('#5D6D7E')
MPL_NAVY, MPL_ACCENT, MPL_ORANGE = '#1F3A5F', '#2E86AB', '#E67E22'

# ---------- données ----------
audit = pd.read_csv(OUT / 'audit_nettoyage.csv'); quality = pd.read_csv(OUT / 'diagnostic_qualite.csv')
sources = pd.read_csv(OUT / 'parties_par_source.csv'); d = pd.read_csv(OUT / 'parties_preparees.csv', usecols=['winner', 'source', 'opening_family', 'increment_code', 'white_id', 'black_id'])
levels = pd.read_csv(OUT / 'ouvertures_par_niveau.csv'); fam = pd.read_csv(OUT / 'familles_eco_par_niveau.csv')
tests = pd.read_csv(OUT / 'tests_independance_niveau.csv'); coh = pd.read_csv(OUT / 'coherence_sources.csv')
cl = pd.read_csv(OUT / 'comparaison_clustering.csv'); means = pd.read_csv(OUT / 'caracteristiques_clusters.csv')
bias = json.loads((OUT / 'biais_clustering.json').read_text())
meta = json.loads((OUT / 'classification_metadata.json').read_text(encoding='utf-8')); scores = pd.read_csv(OUT / 'comparaison_classification.csv')
conf = pd.read_csv(OUT / 'matrice_confusion_test.csv', index_col=0); curves = pd.read_csv(OUT / 'courbes_precision_rappel_test.csv')
raw_csv = pd.read_csv(ROOT / 'data/games.csv')
ECO_DIR = ROOT / 'experiments/phase9'
eco_res = pd.read_csv(ECO_DIR / 'resultats_test_eco.csv').query("population == 'toutes'")
eco_audit = json.loads((ECO_DIR / 'audit_eco.json').read_text(encoding='utf-8'))
eco_frozen = json.loads((ECO_DIR / 'modeles_figes.json').read_text()); EH = int(eco_frozen['horizon']); EM = eco_frozen['modele']
eco_best = eco_res[(eco_res.modele == EM) & (eco_res.horizon == EH)].iloc[0]
eco_dummy = eco_res[(eco_res.modele == 'dummy') & (eco_res.horizon == EH)].iloc[0]
_cls = pd.read_csv(ECO_DIR / 'classes_eco.csv'); eco_cls = _cls[(_cls.population == 'toutes') & (_cls.modele == EM) & (_cls.horizon == EH)].set_index('classe')
_cm = pd.read_csv(ECO_DIR / 'matrices_eco.csv'); eco_cm = _cm[(_cm.population == 'toutes') & (_cm.modele == EM) & (_cm.horizon == EH)].pivot(index='reel', columns='predit', values='n')
csvq = quality[quality.source.str.startswith('csv')].iloc[0]
LEVELS = ['<1200', '1200-1499', '1500-1799', '1800-2099', '2100+']

def fr(x, dgt=3):
    return f'{x:.{dgt}f}'.replace('.', ',')
def ent(x):
    return f'{int(x):,}'.replace(',', ' ')
def pct(x, dgt=1):
    return f'{100*x:.{dgt}f} %'.replace('.', ',')

n_raw = int(quality.lignes.sum()); n_clean = int(audit.restantes.iloc[-1])
counts = d.winner.value_counts()
n_tests = len(levels); n_sig = int((levels.p_value < .05).sum()); n_bh = int(levels.significatif_5pct.sum())
corr = coh[['surperformance_relative_csv', 'surperformance_relative_pgn']].corr().iloc[0, 1]
wadv = fam[fam.couleur == 'white'].assign(w=lambda x: x.surperformance * x.parties).groupby('niveau').apply(lambda x: x.w.sum() / x.parties.sum(), include_groups=False).reindex(LEVELS)
chosen = cl[cl.retenu].iloc[0]
val = scores[scores.ensemble == 'validation'].set_index('modele'); trn = scores[scores.ensemble == 'train'].set_index('modele')
test = scores[scores.ensemble == 'test_final'].iloc[0]; unseen = scores[scores.ensemble == 'test_joueurs_inconnus']
best = meta['best_model']; c = meta['counts']
FR_MODEL = {'Dummy': 'Dummy (référence)', 'Logistic Regression': 'Régression logistique', 'Decision Tree': 'Arbre de décision', 'Random Forest': 'Forêt aléatoire'}

# ---------- graphiques ----------
plt.rcParams.update({'font.family': 'Calibri', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

def save(fig, name):
    p = IMG / name; fig.savefig(p, dpi=200, bbox_inches='tight'); plt.close(fig); return p

fig, ax = plt.subplots(figsize=(6.2, 2.2))
lab = ['CSV historique\n2016-2017', 'PGN Lichess\naoût 2026', 'PGN Lichess\nsept. 2026', 'PGN Lichess\noct. 2026']
vals = sources.set_index('source').parties.reindex(['csv_historique_2016_2017', 'pgn_lichess_2026-08', 'pgn_lichess_2026-09', 'pgn_lichess_2026-10']).to_numpy()
bars = ax.barh(lab[::-1], vals[::-1], color=[MPL_ACCENT] * 3 + [MPL_NAVY])
for b, v in zip(bars, vals[::-1]): ax.text(v + 200, b.get_y() + b.get_height() / 2, ent(v), va='center')
ax.set_xlabel('Parties après nettoyage'); ax.set_xlim(0, max(vals) * 1.15)
img_sources = save(fig, 'sources.png')

fig, ax = plt.subplots(figsize=(4.2, 2.6))
order = ['white', 'black', 'draw']; names = ['Victoire Blancs', 'Victoire Noirs', 'Nulle']
b = ax.bar(names, [counts[o] for o in order], color=[MPL_ACCENT, MPL_NAVY, MPL_ORANGE])
for bar, o in zip(b, order): ax.text(bar.get_x() + bar.get_width() / 2, counts[o] + 300, f"{ent(counts[o])}\n({pct(counts[o]/counts.sum())})", ha='center', fontsize=9)
ax.set_ylim(0, counts.max() * 1.25); ax.set_ylabel('Parties')
img_classes = save(fig, 'classes.png')

fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.7))
for ax, color in zip(axes, ['white', 'black']):
    piv = fam[fam.couleur == color].pivot(index='famille_eco', columns='niveau', values='surperformance_relative').reindex(columns=LEVELS)
    im = ax.imshow(piv, cmap='RdBu', vmin=-.06, vmax=.06, aspect='auto')
    ax.set_xticks(range(5), LEVELS, rotation=20, fontsize=8); ax.set_yticks(range(len(piv.index)), piv.index)
    for (i, j), v in np.ndenumerate(piv.to_numpy()):
        if np.isfinite(v): ax.text(j, i, f'{v:+.3f}'.replace('.', ','), ha='center', va='center', fontsize=7.5)
    ax.set_title('Blancs' if color == 'white' else 'Noirs', fontsize=10)
    for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=axes, shrink=.85); cb.set_label('surperformance relative', fontsize=8)
img_heat = save(fig, 'heatmap.png')

fig, ax = plt.subplots(figsize=(6.2, 2.4))
ax.plot(LEVELS, wadv.to_numpy(), 'o-', color=MPL_NAVY, lw=2)
for x, v in zip(LEVELS, wadv.to_numpy()): ax.text(x, v + .003, f'{v:+.3f}'.replace('.', ','), ha='center', fontsize=9)
ax.axhline(0, color='grey', lw=.8, ls='--'); ax.set_ylabel('Score − score attendu'); ax.set_xlabel("Tranche d'Elo")
ax.set_title('Avantage des Blancs au-delà de l\'Elo, selon le niveau', fontsize=10)
img_white = save(fig, 'white_adv.png')

fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.5))
km = cl[cl.modele == 'K-Means']
axes[0].plot(km.k, km.inertie, 'o-', color=MPL_NAVY); axes[0].set_title('Inertie (méthode du coude)', fontsize=10); axes[0].set_xlabel('k')
for name, part in cl.groupby('modele'): axes[1].plot(part.k, part.silhouette, 'o-', label=name, color=MPL_NAVY if name == 'K-Means' else MPL_ORANGE)
axes[1].axvline(chosen.k, color='grey', ls='--', lw=.8); axes[1].set_title('Silhouette', fontsize=10); axes[1].set_xlabel('k'); axes[1].legend(fontsize=8)
img_k = save(fig, 'choix_k.png')

fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8), sharey=True)
palette = ['#2E86AB', '#A23B72', '#F18F01', '#1F3A5F', '#6A994E']
for ax, color in zip(axes, ['white', 'black']):
    left = np.zeros(len(means))
    for f, col in zip('ABCDE', palette):
        v = means[f'{color}_{f}'].to_numpy(); ax.barh([f'Groupe {k}' for k in means.cluster], v, left=left, color=col, label=f); left += v
    ax.set_xlim(0, 1); ax.set_title('Répertoire avec les ' + ('Blancs' if color == 'white' else 'Noirs'), fontsize=10); ax.invert_yaxis() if color == 'white' else None
axes[1].legend(title='Famille ECO', fontsize=8, title_fontsize=8, bbox_to_anchor=(1.02, 1), loc='upper left')
img_clusters = save(fig, 'clusters.png')

fig, ax = plt.subplots(figsize=(6.2, 2.6))
models = ['Dummy', 'Logistic Regression', 'Decision Tree', 'Random Forest']; x = np.arange(4)
ax.bar(x - .2, [trn.loc[m, 'f1_macro'] for m in models], .4, label='Entraînement', color=MPL_ACCENT)
ax.bar(x + .2, [val.loc[m, 'f1_macro'] for m in models], .4, label='Validation', color=MPL_NAVY)
for i, m in enumerate(models):
    ax.text(i - .2, trn.loc[m, 'f1_macro'] + .01, fr(trn.loc[m, 'f1_macro'], 2), ha='center', fontsize=8)
    ax.text(i + .2, val.loc[m, 'f1_macro'] + .01, fr(val.loc[m, 'f1_macro'], 2), ha='center', fontsize=8)
ax.set_xticks(x, [FR_MODEL[m].replace(' (référence)', '') for m in models]); ax.set_ylabel('F1 macro'); ax.set_ylim(0, .65); ax.legend(fontsize=8)
img_models = save(fig, 'modeles.png')

fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9))
lbl = {'black': 'Noirs', 'draw': 'Nulle', 'white': 'Blancs'}
m = conf.to_numpy(); axes[0].imshow(m, cmap='Blues')
for (i, j), v in np.ndenumerate(m): axes[0].text(j, i, ent(v), ha='center', va='center', color='white' if v > m.max() / 2 else 'black')
axes[0].set_xticks(range(3), [lbl[k] for k in conf.columns]); axes[0].set_yticks(range(3), [lbl[k] for k in conf.index])
axes[0].set_xlabel('Prédit'); axes[0].set_ylabel('Réel'); axes[0].set_title('Matrice de confusion (test)', fontsize=10)
for s in axes[0].spines.values(): s.set_visible(False)
for (label, part), col in zip(curves.groupby('classe'), [MPL_NAVY, MPL_ORANGE, MPL_ACCENT]):
    axes[1].plot(part.rappel, part.precision, label=f"{lbl[label]} (AP = {fr(test['ap_' + label], 2)})", color=col)
axes[1].set_xlabel('Rappel'); axes[1].set_ylabel('Précision'); axes[1].set_title('Courbes précision-rappel (test)', fontsize=10); axes[1].legend(fontsize=8)
img_eval = save(fig, 'evaluation.png')

fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.9))
names_eco = {'dummy': 'Dummy', 'table': 'Table de correspondance', 'logistique': 'Régression logistique', 'extratrees': 'ExtraTrees'}
for (name, lab_), col in zip(names_eco.items(), ['#999999', MPL_ORANGE, MPL_NAVY, MPL_ACCENT]):
    part = eco_res[eco_res.modele == name].sort_values('horizon'); axes[0].plot(part.horizon, part.accuracy, 'o-', label=lab_, color=col)
axes[0].set_xticks([2, 4, 6, 8, 10]); axes[0].set_ylim(0, 1.02); axes[0].set_xlabel('Demi-coups observés'); axes[0].set_ylabel('Accuracy (test)')
axes[0].set_title('Accuracy selon le nombre de coups vus', fontsize=10); axes[0].legend(fontsize=7.5, loc='center left', bbox_to_anchor=(0.02, 0.55))
mm = eco_cm.reindex(index=list('ABCDE'), columns=list('ABCDE')).to_numpy(); axes[1].imshow(mm, cmap='Blues')
for (i, j), v in np.ndenumerate(mm): axes[1].text(j, i, ent(v), ha='center', va='center', fontsize=8, color='white' if v > mm.max() / 2 else 'black')
axes[1].set_xticks(range(5), list('ABCDE')); axes[1].set_yticks(range(5), list('ABCDE')); axes[1].set_xlabel('Famille prédite'); axes[1].set_ylabel('Famille réelle')
axes[1].set_title(f'Matrice de confusion (test, {EH} demi-coups)', fontsize=10)
for sp in axes[1].spines.values(): sp.set_visible(False)
img_eco = save(fig, 'eco.png')

import joblib
from matplotlib.patches import FancyBboxPatch
_pipe = joblib.load(ROOT / 'models/classification_pipeline.joblib'); _prep = _pipe.named_steps['prep']; _tree = _pipe.named_steps['model']
_names = _prep.get_feature_names_out(); _tr = _tree.tree_; _sc = _prep.named_transformers_['num'].named_steps['scale']
_NUM = ['white_rating', 'black_rating', 'elo_diff', 'elo_mean']; _LBL = {'white_rating': 'Elo Blancs', 'black_rating': 'Elo Noirs', 'elo_diff': "écart d'Elo (Blancs − Noirs)", 'elo_mean': 'Elo moyen'}
def _label(n):
    f = _names[_tr.feature[n]]; th = _tr.threshold[n]
    if f.startswith('num__'):
        i = _NUM.index(f[5:]); return f'{_LBL[f[5:]]} ≤ {th * _sc.scale_[i] + _sc.mean_[i]:.0f} ?'
    return f'{f.split("__")[1]} ?'
fig, ax = plt.subplots(figsize=(9, 4.2)); ax.set_xlim(-.02, 1.02); ax.set_ylim(0, 1); ax.axis('off')
def _box(x, y, text, color):
    ax.add_patch(FancyBboxPatch((x - .115, y - .09), .23, .18, boxstyle='round,pad=0.01', fc=color, ec='#1F3A5F', lw=1))
    ax.text(x, y, text, ha='center', va='center', fontsize=7.4)
def _draw(n, x, y, dx, depth):
    leaf = _tr.children_left[n] == -1 or depth == 2
    v = _tr.value[n][0]; v = v / v.sum(); cls = _tree.classes_[v.argmax()]
    if leaf:
        txt = f"{int(_tr.n_node_samples[n])} parties\nBlancs {v[2]:.0%} · Noirs {v[0]:.0%}\nNulle {v[1]:.0%}\n→ prédit : {dict(white='Blancs', black='Noirs', draw='Nulle')[cls]}"
        _box(x, y, txt, '#EAF2F8' if cls == 'white' else '#F6E3EC'); return
    _box(x, y, f"{_label(n)}\n{int(_tr.n_node_samples[n])} parties", '#FFF4E5')
    for child, sign, xx in [(_tr.children_left[n], 'oui', x - dx), (_tr.children_right[n], 'non', x + dx)]:
        ax.plot([x, xx], [y - .09, y - .37 + .09], color='#5D6D7E', lw=1); ax.text((x + xx) / 2 + (-.035 if sign == 'oui' else .035), y - .185, sign, fontsize=8, color='#1F3A5F', ha='center', fontweight='bold')
        _draw(child, xx, y - .37, dx / 2, depth + 1)
_draw(0, .5, .88, .25, 0)
ax.set_title('Les deux premiers niveaux de l\'arbre de décision entraîné (le modèle complet a 4 niveaux)', fontsize=9.5)
img_tree = save(fig, 'arbre.png')

fig, ax = plt.subplots(figsize=(7.4, 2.4)); ax.axis('off')
for r in range(5):
    for k in range(5):
        is_val = k == r
        ax.add_patch(plt.Rectangle((k * .17 + .12, .8 - r * .17), .16, .12, fc=MPL_ORANGE if is_val else MPL_ACCENT, ec='white'))
        ax.text(k * .17 + .20, .86 - r * .17, 'valide' if is_val else 'apprend', ha='center', va='center', fontsize=7, color='white')
    ax.text(.10, .86 - r * .17, f'Essai {r + 1}', ha='right', va='center', fontsize=8)
ax.text(1.0, .55, 'Score final\n= moyenne\ndes 5 F1', ha='center', va='center', fontsize=8.5, bbox=dict(fc='#EAF2F8', ec='#1F3A5F'))
ax.set_xlim(0, 1.1); ax.set_ylim(0, 1); ax.set_title("Validation croisée à 5 plis : l'ensemble d'entraînement est coupé en 5 morceaux", fontsize=9.5)
img_cv = save(fig, 'cv.png')

p3 = pd.read_csv(ROOT / 'experiments/phase3/comparaison_modeles.csv')

from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score as _f1, accuracy_score as _acc
from chess_project import stratified_split, FEATURES, LEVEL_BINS, LEVEL_LABELS
_full = pd.read_csv(OUT / 'parties_preparees.csv')
_tr_i, _va_i, _te_i = stratified_split(_full); _te = _full.loc[_te_i]
_pred = _pipe.predict(_te[FEATURES])
assert abs(_f1(_te.winner, _pred, average='macro') - test.f1_macro) < 1e-9, 'découpage différent du pipeline'
_pi = permutation_importance(_pipe, _te[FEATURES], _te.winner, scoring='f1_macro', n_repeats=10, random_state=42, n_jobs=1)
imp = pd.Series(_pi.importances_mean, index=FEATURES).sort_values()
imp_sd = pd.Series(_pi.importances_std, index=FEATURES).reindex(imp.index)
FEAT_FR = {'white_rating': 'Elo des Blancs', 'black_rating': 'Elo des Noirs', 'elo_diff': "Écart d'Elo", 'elo_mean': 'Elo moyen',
           'eco_family': 'Famille ECO', 'opening_family': "Nom de l'ouverture", 'increment_code': 'Cadence'}
fig, ax = plt.subplots(figsize=(6.4, 2.6))
ax.barh([FEAT_FR[k] for k in imp.index], imp.to_numpy(), xerr=imp_sd.to_numpy(), color=[MPL_NAVY if v == imp.max() else MPL_ACCENT for v in imp])
for i, v in enumerate(imp.to_numpy()): ax.text(max(v, 0) + .004, i, f'{v:+.3f}'.replace('.', ','), va='center', fontsize=8)
ax.axvline(0, color='grey', lw=.8); ax.set_xlabel('Perte de F1 macro quand la variable est mélangée au hasard')
ax.set_xlim(min(0, imp.min()) - .01, imp.max() * 1.25)
img_imp = save(fig, 'importance.png')
_lv = pd.cut(_te.elo_mean, LEVEL_BINS, right=False, labels=LEVEL_LABELS)
lvl_perf = pd.DataFrame([{'niveau': l, 'n': int((_lv == l).sum()),
                          'acc': _acc(_te.winner[_lv == l], _pred[(_lv == l).to_numpy()]),
                          'f1': _f1(_te.winner[_lv == l], _pred[(_lv == l).to_numpy()], average='macro'),
                          'maj': _te.winner[_lv == l].value_counts(normalize=True).max(),
                          'nul': (_te.winner[_lv == l] == 'draw').mean()} for l in LEVEL_LABELS])

# ---------- styles ----------
ss = {
    'title': ParagraphStyle('t', fontName='Body-Bold', fontSize=28, leading=34, textColor=NAVY, alignment=TA_CENTER),
    'subtitle': ParagraphStyle('st', fontName='Body', fontSize=14, leading=19, textColor=GREY, alignment=TA_CENTER),
    'h1': ParagraphStyle('h1', fontName='Body-Bold', fontSize=18, leading=22, textColor=NAVY, spaceBefore=4, spaceAfter=8),
    'h2': ParagraphStyle('h2', fontName='Body-Bold', fontSize=13, leading=16, textColor=ACCENT, spaceBefore=10, spaceAfter=4),
    'body': ParagraphStyle('b', fontName='Body', fontSize=10.5, leading=14.5, alignment=TA_JUSTIFY, spaceAfter=5),
    'bullet': ParagraphStyle('bl', fontName='Body', fontSize=10.5, leading=14, leftIndent=14, bulletIndent=4, spaceAfter=2),
    'cell': ParagraphStyle('c', fontName='Body', fontSize=9, leading=11.5),
    'cellb': ParagraphStyle('cb', fontName='Body-Bold', fontSize=9, leading=11.5, textColor=colors.white),
    'caption': ParagraphStyle('cap', fontName='Body-Italic', fontSize=8.5, leading=11, textColor=GREY, alignment=TA_CENTER, spaceAfter=8),
    'box': ParagraphStyle('bx', fontName='Body', fontSize=10.5, leading=14.5),
}
P = lambda t, s='body': Paragraph(t, ss[s])
B = lambda items: [Paragraph(i, ss['bullet'], bulletText='•') for i in items]

def table(rows, widths, header=True, zebra=True, align_right_from=None):
    data = [[Paragraph(str(x), ss['cellb'] if (header and i == 0) else ss['cell']) for x in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [('GRID', (0, 0), (-1, -1), .4, colors.HexColor('#C9D6E3')), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
          ('TOPPADDING', (0, 0), (-1, -1), 3.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 3.5)]
    if header: st.append(('BACKGROUND', (0, 0), (-1, 0), NAVY))
    if zebra:
        for i in range(1 if header else 0, len(rows)):
            if i % 2 == 0: st.append(('BACKGROUND', (0, i), (-1, i), LIGHT))
    t.setStyle(TableStyle(st)); return t

def box(text, kind='info'):
    bg, border = {'info': (LIGHT, ACCENT), 'ok': (GREEN, GREENB), 'warn': (ORANGE, ORANGEB)}[kind]
    t = Table([[Paragraph(text, ss['box'])]], colWidths=[16.4 * cm])
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), bg), ('LINEBEFORE', (0, 0), (0, -1), 3, border),
                           ('LEFTPADDING', (0, 0), (-1, -1), 10), ('RIGHTPADDING', (0, 0), (-1, -1), 10),
                           ('TOPPADDING', (0, 0), (-1, -1), 7), ('BOTTOMPADDING', (0, 0), (-1, -1), 7)]))
    return KeepTogether([Spacer(1, 4), t, Spacer(1, 6)])

def img(path, width_cm, caption=None):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(path)).getSize(); w = width_cm * cm
    items = [Image(str(path), width=w, height=w * ih / iw)]
    if caption: items.append(P(caption, 'caption'))
    return KeepTogether(items)

# ---------- contenu ----------
S = []
S += [Spacer(1, 4.2 * cm), P('Parties d\'échecs', 'title'), P('ouvertures et profils de joueurs', 'title'), Spacer(1, .6 * cm),
      P('Projet fil rouge — Module Data Mining', 'subtitle'), P('5<super>e</super> année Ingénierie Informatique et Réseaux · 5IIRK-DDSI G1 · 2026-2027', 'subtitle'),
      Spacer(1, 1.6 * cm)]
cover = Table([[Paragraph('<b>Équipe 02</b><br/>EL BEHJA Nouha<br/>GARTITE Yassine', ParagraphStyle('cv', parent=ss['box'], alignment=TA_CENTER, fontSize=13, leading=19))]], colWidths=[8 * cm])
cover.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), LIGHT), ('LINEABOVE', (0, 0), (-1, 0), 3, NAVY), ('TOPPADDING', (0, 0), (-1, -1), 12), ('BOTTOMPADDING', (0, 0), (-1, -1), 12)]))
S += [cover, Spacer(1, 2.2 * cm),
      P('<i>« Quelles ouvertures mènent plus souvent à la victoire selon le niveau des joueurs, et quels profils de joueurs se distinguent par leur style d\'ouvertures ? »</i>', 'subtitle'),
      NextPageTemplate('main'), PageBreak()]

S += [P('Sommaire', 'h1')]
toc = [('1', 'Le sujet et la démarche'), ('2', 'Les données : du format PGN au tableau'), ('3', 'Qualité des données et prétraitement'),
       ('4', 'Transformation des données'), ('5', 'Question 1 — Ouvertures et victoire selon le niveau'), ('6', 'Question 2 — Profils de joueurs'),
       ('7', 'Algorithmes : concepts et entraînement'), ('8', 'Modèle 1 — Prédire le résultat (importance, robustesse)'), ('9', 'Modèle 2 — Reconnaître l\'ouverture (95,8 %)'), ('10', 'Correspondance avec le cours'), ('11', 'Limites et conclusion'), ('A', 'Annexe — Fichiers et exécution')]
S += [table([[n, t] for n, t in toc], [1.2 * cm, 15.2 * cm], header=False), Spacer(1, .8 * cm)]
S += [PageBreak(), P('Résumé exécutif', 'h1'),
      P(f'Nous avons décodé <b>30 000 parties Lichess au format PGN</b> (2026) et les avons réunies avec <b>{ent(len(raw_csv))} parties historiques</b> (2016-2017). Après diagnostic et nettoyage, '
        f'<b>{ent(n_clean)} parties</b> ont été analysées selon le processus KDD du cours. Quatre résultats principaux :')]
S += [table([['', 'Résultat', 'Chiffre clé'],
             ['1', '<b>Aucune ouverture fiable identifiée dans ces échantillons.</b> Ces résultats sont descriptifs.', f'{n_bh} ouverture significative sur {n_tests} testées ; corrélation entre sources {fr(corr, 2)}'],
             ['2', '<b>L\'avantage des Blancs dépend du niveau</b> : les estimations varient selon le niveau.', f'{fr(wadv.iloc[0])} sous 1200 Elo, {fr(wadv.iloc[-1])} au-dessus de 2100'],
             ['3', f'<b>{int(chosen.k)} profils de joueurs</b> se distinguent par leur répertoire (1.e4 e5, 1.d4, ouvertures de flanc…).', f'silhouette {fr(chosen.silhouette)} · stabilité ARI {fr(chosen.stabilite_ari_moyenne, 2)}'],
             ['4', '<b>Deux modèles de classification</b> : prédire le vainqueur reste difficile ; reconnaître l\'ouverture à partir des premiers coups est très fiable.', f'résultat : {pct(test.accuracy)} (F1 {fr(test.f1_macro)}) · ouverture : <b>{pct(eco_best.accuracy)}</b>']],
            [0.8 * cm, 9.4 * cm, 6.2 * cm])]
S += [box('<b>Message principal</b> : les taux bruts ne démontrent pas un effet causal des ouvertures. Les échantillons sont non aléatoires.', 'ok')]
S += [P('Apports de méthode', 'h2')]
S += B(['<b>Décodage</b> de 30 000 parties PGN avec python-chess, chaque coup étant rejoué pour vérifier sa légalité.',
        '<b>Diagnostic qualité</b> : 945 identifiants répétés supprimés et une anomalie d\'exactitude détectée (46 % des dates arrondies), donc les dates ont été écartées.',
        '<b>Contrôle du hasard</b> : correction de Benjamini-Hochberg par couleur et niveau ; la correction globale exploratoire ne retient aucune association.',
        '<b>Évaluation honnête</b> : F1 macro plutôt qu\'accuracy, annotations d’ouverture rétrospectives dont l’horizon de disponibilité est inconnu, test utilisé une seule fois, forêt aléatoire écartée pour surapprentissage.'])
S += [PageBreak()]

# 1
S += [P('1. Le sujet et la démarche', 'h1'), P('1.1 La problématique', 'h2'),
      P('Le sujet de l\'équipe 02 demande de <b>décoder des parties Lichess au format PGN</b>, de <b>relier les ouvertures à la victoire selon le niveau</b> des joueurs, puis de <b>regrouper les joueurs par style d\'ouvertures</b>. Deux questions guident tout le projet :')]
S += B(['<b>Question 1 (description)</b> : quelles ouvertures mènent plus souvent à la victoire, pour chaque couleur et chaque niveau d\'Elo ?',
        '<b>Question 2 (non supervisé)</b> : quels groupes de joueurs se distinguent par leur répertoire d\'ouvertures ?',
        '<b>Complément (supervisé)</b> : peut-on prédire le résultat d\'une partie (victoire des Blancs, nulle, victoire des Noirs) à partir de l\'Elo, de l\'ouverture et de la cadence ?'])
S += [P('1.2 Le processus KDD', 'h2'),
      P('Le projet suit le processus <b>KDD</b> (Knowledge Discovery in Databases) vu au chapitre 1 du cours. Toutes les étapes sont réalisées par un seul programme, <font face="Courier">chess_project.py</font>.')]
S += [table([['Étape', 'Ce qu\'on fait dans le projet'],
             ['0. Compréhension', 'Définir les questions, l\'unité d\'observation (une partie) et les critères de réussite'],
             ['1. Sélection', 'Décoder 30 000 parties PGN avec python-chess et ajouter le CSV historique'],
             ['2. Prétraitement', 'Supprimer doublons et incohérences, contrôler manquants et valeurs aberrantes'],
             ['3. Transformation', 'Créer les niveaux d\'Elo, le score attendu, encoder et standardiser'],
             ['4. Data mining', 'Analyse ouvertures × niveau, clustering des joueurs, modèles de prédiction'],
             ['5. Évaluation', 'Tests statistiques, silhouette et stabilité, métriques de classification']], [3.6 * cm, 12.8 * cm])]
S += [P('1.3 Critères de réussite fixés au départ', 'h2')]
S += B(['au moins <b>30 parties</b> pour interpréter un taux de victoire ;',
        'un résultat doit rester <b>significatif après correction</b> des comparaisons multiples ;',
        'un motif doit se <b>retrouver dans les deux sources</b> de données (validité, chapitre 1) ;',
        'des profils <b>stables</b> (même résultat sur des sous-échantillons) et <b>interprétables</b>.'])
S += [PageBreak()]

# 2
pgn_example = ('[White "Babak-Chalus"]  [Black "DAN-NC"]  [Result "0-1"]<br/>'
               '[WhiteElo "1729"]  [BlackElo "1735"]  [ECO "A00"]<br/>'
               '[Opening "Saragossa Opening"]  [TimeControl "60+0"]<br/>1. c3 d5 2. d3 c6 3. Nd2 Nf6 4. Qc2 Bf5 ...')
S += [P('2. Les données : du format PGN au tableau', 'h1'), P('2.1 Deux sources', 'h2')]
S += [table([['Source', 'Contenu', 'Rôle'],
             ['PGN Lichess 2026<br/>(3 fichiers)', '30 000 parties (août, septembre, octobre 2026) extraites de la base officielle Lichess', '<b>Source principale</b>, à décoder'],
             ['games.csv', f'{ent(len(raw_csv))} parties Lichess de 2016-2017, déjà sous forme de tableau ({raw_csv.shape[1]} colonnes)', 'Deuxième source, pour <b>vérifier</b> les résultats']],
            [3.4 * cm, 8.8 * cm, 4.2 * cm])]
S += [P('2.2 Qu\'est-ce que le format PGN ?', 'h2'),
      P('Le PGN (<i>Portable Game Notation</i>) est un format texte propre aux échecs. Chaque partie contient des en-têtes entre crochets, puis la liste des coups. Ce n\'est pas un tableau : il faut le <b>décoder</b> avant toute analyse.')]
ex = Table([[Paragraph(pgn_example, ParagraphStyle('code', fontName='Courier', fontSize=8.5, leading=11.5))]], colWidths=[16.4 * cm])
ex.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F4F6F7')), ('BOX', (0, 0), (-1, -1), .5, colors.HexColor('#C9D6E3')), ('LEFTPADDING', (0, 0), (-1, -1), 10), ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 6)]))
S += [ex, Spacer(1, 6), P('2.3 Le décodage avec python-chess', 'h2')]
S += B(['<b>Lecture des en-têtes</b> : joueurs, Elo, résultat, code et nom d\'ouverture, cadence, date.',
        '<b>Rejeu de chaque coup</b> sur un échiquier virtuel : la légalité de la partie est ainsi vérifiée, et les coups sont convertis en notation standard (SAN).',
        '<b>Conversion</b> dans le même format que le CSV ; la cadence « 180+2 » (secondes) devient « 3+2 » (minutes).',
        '<b>Rejet</b> des parties avec une erreur, sans coup, sans résultat décidé, avec un joueur inconnu ou une variante non standard. Résultat : les 30 000 parties sont valides.'])
S += [P('2.4 Contenu des datasets : les 16 colonnes', 'h2'),
      P('Le décodage des PGN produit exactement les mêmes colonnes que <font face="Courier">games.csv</font>. Exemple réel : la première ligne du CSV.')]
_r0 = raw_csv.iloc[0]
_desc = [('id', 'Identifiant unique de la partie'), ('rated', 'Partie classée (comptée pour l\'Elo) ou amicale'), ('created_at', 'Date de début (millisecondes)'),
         ('last_move_at', 'Date du dernier coup'), ('turns', 'Nombre de demi-coups joués'), ('victory_status', 'Fin de partie : mat, abandon, temps, nulle'),
         ('winner', '<b>Résultat : white, black ou draw</b>'), ('increment_code', 'Cadence : minutes + secondes ajoutées par coup'), ('white_id', 'Pseudo du joueur des Blancs'),
         ('white_rating', 'Elo des Blancs (niveau)'), ('black_id', 'Pseudo du joueur des Noirs'), ('black_rating', 'Elo des Noirs'), ('moves', 'Tous les coups (notation SAN)'),
         ('opening_eco', 'Code ECO de l\'ouverture (A00 à E99)'), ('opening_name', 'Nom de l\'ouverture'), ('opening_ply', 'Demi-coups qui définissent l\'ouverture')]
S += [table([['Colonne', 'Signification', 'Exemple']] + [[f'<font face="Courier">{k}</font>', d, str(_r0[k])[:34] + ('…' if len(str(_r0[k])) > 34 else '')] for k, d in _desc], [3.4 * cm, 7.6 * cm, 5.4 * cm])]
S += [P(f'Les deux sources sont fusionnées dans un tableau commun avec une colonne <font face="Courier">source</font> : <b>{ent(n_raw)} parties brutes</b>.'),
      img(img_sources, 14, 'Figure 1 — Nombre de parties par source après nettoyage'), PageBreak()]

# 3
S += [P('3. Qualité des données et prétraitement', 'h1'),
      P('Le chapitre 2 du cours rappelle le principe <i>« garbage in, garbage out »</i> : aucun algorithme ne corrige des données fausses. Avant toute analyse, on diagnostique, on nettoie et on vérifie.'),
      P('3.1 Types et rôles des variables', 'h2')]
S += [table([['Variable', 'Type (cours)', 'Rôle'],
             ['id, white_id, black_id', 'Identifiant', 'Jamais utilisé pour apprendre'],
             ['white_rating, black_rating (Elo)', 'Quantitative discrète', 'Variable d\'analyse'],
             ['opening_name, opening_eco (ouverture)', 'Qualitative nominale', 'Variable d\'analyse'],
             ['increment_code (cadence)', 'Qualitative nominale', 'Variable d\'analyse'],
             ['winner (résultat)', 'Qualitative nominale', '<b>Variable cible</b> (à prédire)'],
             ['Niveau d\'Elo (créé à l\'étape 3)', 'Qualitative <b>ordinale</b>', 'Variable d\'analyse'],
             ['turns, victory_status, moves', 'Connues après la partie', '<b>Exclues</b> des modèles (fuite de données)']], [6.2 * cm, 4.6 * cm, 5.6 * cm])]
q1, q3 = raw_csv.white_rating.quantile([.25, .75]); iqr = q3 - q1
S += [P('3.2 Diagnostic (les 5 contrôles du cours)', 'h2')]
S += [table([['Contrôle', 'Commande', 'Résultat sur games.csv'],
             ['Dimensions', 'df.shape', f'{ent(len(raw_csv))} lignes × {raw_csv.shape[1]} colonnes'],
             ['Types', 'df.info()', 'nombres (Elo, coups) et textes (joueurs, ouverture, résultat)'],
             ['Valeurs manquantes', 'df.isna().sum()', f'<b>{int(raw_csv.isna().sum().sum())}</b> valeur manquante'],
             ['Doublons', 'df.duplicated().sum()', f'<b>{int(raw_csv.duplicated().sum())}</b> doublons exacts, {int(raw_csv.id.duplicated().sum())} identifiants répétés'],
             ['Statistiques', 'df.describe()', f'Elo de {raw_csv.white_rating.min()} à {max(raw_csv.white_rating.max(), raw_csv.black_rating.max())} : plausible']],
            [3.6 * cm, 4.2 * cm, 8.6 * cm])]
S += [P('3.3 Valeurs manquantes', 'h2')]
S += B(['Le CSV ne contient <b>aucune valeur manquante</b>.',
        'Après la fusion, deux colonnes sont vides pour les 30 000 parties PGN (<font face="Courier">last_move_at</font>, <font face="Courier">opening_ply</font>) : le format PGN ne contient pas ces informations. Ces colonnes ne servent à aucune analyse : on ne les impute pas et on ne supprime aucune ligne.',
        'Par sécurité, le pipeline des modèles impute quand même par la <b>médiane</b> (nombres) et par la <b>modalité la plus fréquente</b> (catégories), comme le conseille le cours.'])
S += [P('3.4 Valeurs aberrantes (méthode IQR)', 'h2'),
      P(f'Pour l\'Elo des Blancs : Q1 = {q1:.0f}, Q3 = {q3:.0f}, IQR = {iqr:.0f}. Les bornes Q1 − 1,5 × IQR et Q3 + 1,5 × IQR valent <b>{q1-1.5*iqr:.0f}</b> et <b>{q3+1.5*iqr:.0f}</b> : '
        f'<b>{int(csvq.white_rating_hors_iqr)} joueurs</b> sont hors bornes. Le cours demande de classer chaque cas en erreur ou en valeur réelle rare. Un joueur à 2 700 Elo existe vraiment : ce sont des <b>valeurs réelles</b>, que l\'on garde. Seuls les Elo hors du domaine [100, 3 500] seraient supprimés (aucun ici).')]
S += [KeepTogether([P('3.5 Doublons et incohérences : règles écrites et comptées', 'h2'), table([['Règle de nettoyage', 'Supprimées', 'Restantes']] + [[r.etape, ent(r.supprimees), ent(r.restantes)] for r in audit.itertuples()], [10.4 * cm, 3 * cm, 3 * cm])])]
S += [box(f'<b>Anomalie détectée (dimension « exactitude » du cours)</b> : {pct(csvq.created_at_arrondi_1e7_ms, 0)} des dates du CSV sont arrondies (valeurs du type <font face="Courier">1.50421E+12</font>, typiques d\'un fichier passé par Excel), '
          f'et {pct(csvq.created_egal_last_move, 0)} des parties ont une date de fin égale à la date de début, ce qui peut refléter un problème de précision. Décision : <b>ces dates ne sont pas utilisées</b>.', 'warn')]
S += [img(img_classes, 9, f'Figure 2 — Répartition des {ent(n_clean)} parties nettoyées : les nulles sont rares'), PageBreak()]

# 4
S += [P('4. Transformation des données', 'h1'), P('Le chapitre 1 du cours présente la transformation comme la mise en forme des données pour l\'analyse. Cinq transformations sont appliquées :')]
S += [table([['Transformation', 'Exemple', 'Pourquoi'],
             ['Variables dérivées', 'différence d\'Elo, Elo moyen, famille ECO (A à E), nom principal de l\'ouverture', 'Des variables plus parlantes que les données brutes'],
             ['<b>Discrétisation</b>', 'Elo → 5 niveaux : &lt;1200, 1200-1499, 1500-1799, 1800-2099, 2100+', 'Répondre « selon le niveau » (question 1)'],
             ['Score attendu', 'E = 1 / (1 + 10<super>(Elo adverse − Elo)/400</super>) ; 1500 contre 1100 donne environ 0,91', 'Tenir compte de la force de l\'adversaire'],
             ['<b>Encodage One-Hot</b>', 'une colonne 0/1 par ouverture', 'Éviter qu\'un code « 1, 2, 3 » crée un ordre artificiel (piège du cours)'],
             ['<b>Standardisation</b>', 'Elo ramené à une moyenne de 0 et un écart-type de 1', 'Rendre les variables comparables entre elles']],
            [3.6 * cm, 7 * cm, 5.8 * cm])]
S += [P('Les familles ECO', 'h2'), P('Le code ECO classe toutes les ouvertures en cinq familles, identifiées par la première lettre du code :')]
S += [table([['Famille', 'Description'], ['A', 'Ouvertures de flanc (1.c4, 1.Cf3, coups irréguliers)'], ['B', 'Défenses semi-ouvertes après 1.e4 (sicilienne, Caro-Kann, scandinave…)'],
             ['C', 'Jeux ouverts 1.e4 e5 et défense française'], ['D', 'Jeux fermés 1.d4 d5 (gambit dame, défense slave…)'], ['E', 'Défenses indiennes 1.d4 Cf6 (est-indienne, nimzo-indienne…)']], [2.2 * cm, 14.2 * cm])]
S += [box('<b>Règle anti-fuite (chapitre 2)</b> : les calculs qui apprennent quelque chose des données (médiane, moyenne, écart-type, encodage) sont ajustés <b>uniquement sur les données d\'entraînement</b>, dans un <i>pipeline</i> scikit-learn. On sépare d\'abord, on prétraite ensuite.', 'info'), PageBreak()]
S += [P('Récapitulatif : les décisions de méthode', 'h1'),
      P('Chaque étape a demandé un choix. Le tableau rassemble les décisions importantes, l\'option écartée et la raison, pour montrer que les choix ont été <b>argumentés avant de voir les résultats</b>.')]
S += [table([['Décision prise', 'Option écartée', 'Pourquoi'],
             ['Ne pas utiliser les dates', 'Les corriger', '46 % sont arrondies à environ 2,8 h : impossible de retrouver la vraie valeur (exactitude).'],
             ['Garder les Elo hors IQR', 'Les supprimer', 'Ce sont de vrais joueurs très forts ou très faibles ; les supprimer effacerait les experts.'],
             ['Supprimer les 945 identifiants répétés', 'Les garder', 'Une même partie comptée deux fois fausse les taux et peut passer de l\'entraînement au test.'],
             ['Ne pas imputer les colonnes vides des PGN', 'Imputer', 'Ces colonnes ne servent à aucune analyse ; imputer fabriquerait des données.'],
             ['Surperformance plutôt que taux de victoire brut', 'Taux brut', 'Le taux brut dépend de la force des adversaires ; la surperformance corrige par l\'Elo.'],
             ['Correction de Benjamini-Hochberg', 'Seuil p &lt; 0,05 seul', '501 tests : le hasard seul donnerait environ 25 « découvertes ».'],
             ['Profils avec couleurs séparées', 'Un seul profil global', 'Avec les Noirs, l\'ouverture dépend aussi du premier coup de l\'adversaire.'],
             ['Cible winner, sans variables d\'après-partie', 'Ajouter turns, victory_status', 'Fuite de données : on dépasserait 90 % en « trichant ».'],
             ['F1 macro pour choisir', 'Accuracy', 'Le Dummy atteint déjà 50 % ; l\'accuracy ignore les nulles.'],
             ['Arbre de décision', 'Forêt aléatoire', 'La forêt surapprend (écart de 0,14 entre entraînement et validation).']],
            [4.6 * cm, 3.6 * cm, 8.2 * cm])]
S += [PageBreak()]

# 5
S += [P('5. Question 1 — Ouvertures et victoire selon le niveau', 'h1'), P('5.1 Méthode', 'h2')]
S += B(['Chaque partie est vue des deux côtés : une ligne pour le joueur des Blancs et une pour celui des Noirs.',
        'Pour chaque combinaison <b>couleur × niveau × ouverture</b> d\'au moins 30 parties : taux de victoire (avec intervalle de confiance de Wilson), score moyen (victoire 1, nulle 0,5, défaite 0) et score attendu.',
        '<b>Le piège</b> : une ouverture peut sembler gagnante simplement parce qu\'elle est jouée contre des adversaires plus faibles. On calcule donc la <b>surperformance</b> = score réel − score attendu par l\'Elo.',
        'On retire aussi l\'avantage moyen de la couleur dans la tranche (les Blancs surperforment quelle que soit l\'ouverture) : c\'est la <b>surperformance relative</b>.',
        'Un test statistique est fait par ouverture, puis on applique la <b>correction de Benjamini-Hochberg</b>, car on fait des centaines de tests à la fois.',
        'Enfin, on vérifie si les écarts trouvés dans le CSV se retrouvent dans les PGN.'])
S += [img(img_heat, 16, 'Figure 3 — Surperformance relative par famille ECO et niveau : les écarts restent très faibles (proches de 0)')]
S += [P('5.2 Résultats', 'h2')]
S += [table([['Indicateur', 'Valeur', 'Ce que cela veut dire'],
             ['Combinaisons testées', str(n_tests), 'couleur × niveau × ouverture, au moins 30 parties'],
             ['Tests avec p &lt; 0,05', str(n_sig), f'le hasard seul en donnerait environ {round(.05 * n_tests)}'],
             ['Significatives après correction', f'<b>{n_bh}</b>', 'presque aucune ouverture ne se distingue vraiment'],
             ['Corrélation entre les deux sources', fr(corr, 2), 'les écarts ne se reproduisent pas'],
             ['Même sens dans les deux sources', pct(coh.meme_signe.mean(), 0), 'environ une chance sur deux, comme à pile ou face'],
             ['V de Cramér (khi²)', f'≈ {fr(tests.v_cramer.mean(), 2)}', 'lien très faible entre ouverture et résultat']],
            [5.2 * cm, 2.6 * cm, 8.6 * cm])]
S += [img(img_white, 13, 'Figure 4 — L\'avantage des Blancs diminue quand le niveau augmente'),
      box(f'<b>Réponse à la question 1</b> : une fois l\'Elo et la couleur pris en compte, <b>aucune ouverture associée de façon fiable à plus de victoires n’a été identifiée</b> à niveau donné dans ces données. '
          f'<b>Découverte</b> : l\'avantage d\'avoir les Blancs dépasse l\'Elo de {fr(wadv.iloc[0])} sous 1200 Elo, et reste proche de zéro au-dessus de 2100 ({fr(wadv.iloc[-1])}). Le cours rappelle qu\'un bon motif doit être <i>valide</i>, donc se retrouver sur de nouvelles données : les divergences entre sources invitent à la prudence.', 'ok'),
      PageBreak()]

# 6
S += [P('6. Question 2 — Profils de joueurs', 'h1'), P('6.1 Méthode', 'h2')]
S += B([f'On garde les joueurs ayant au moins <b>5 parties avec les Blancs et 5 avec les Noirs</b> : <b>{int(chosen.joueurs)} joueurs</b>.',
        'Chaque joueur est décrit par <b>10 nombres</b> : la part de chaque famille ECO (A à E) dans ses parties avec les Blancs, puis avec les Noirs. Les couleurs sont séparées, car avec les Noirs l\'ouverture dépend aussi du premier coup de l\'adversaire.',
        'Ces proportions sont toutes entre 0 et 1 : elles sont déjà à la même échelle.',
        'On compare <b>2 algorithmes</b>, K-Means et la classification hiérarchique (CAH, méthode de Ward), pour <b>k = 2 à 8</b> groupes, soit 14 essais.',
        'Pour choisir k, on utilise la <b>silhouette</b> (des groupes compacts et bien séparés) et l\'<b>inertie</b> (méthode du coude). On mesure aussi la <b>stabilité</b> : le clustering est refait 10 fois sur 80 % des joueurs, puis comparé avec l\'indice ARI.'])
S += [img(img_k, 16, f'Figure 5 — Choix du nombre de groupes : k = {int(chosen.k)} donne la meilleure silhouette parmi les partitions stables')]
S += [P('6.2 Résultat : 5 profils', 'h2'),
      P(f'Le modèle retenu est <b>K-Means avec k = {int(chosen.k)}</b> : silhouette {fr(chosen.silhouette)}, stabilité ARI {fr(chosen.stabilite_ari_moyenne, 2)}. La CAH est beaucoup moins stable (ARI de {fr(cl[cl.modele=="CAH Ward"].stabilite_ari_moyenne.min(),2)} à {fr(cl[cl.modele=="CAH Ward"].stabilite_ari_moyenne.max(),2)}).')]
style_names = {}
for r in means.itertuples():
    style_names[r.cluster] = r.description
S += [table([['Groupe', 'Joueurs', 'Elo moyen', 'Style (famille dominante)']] + [[str(r.cluster), str(r.joueurs), f'{r.elo_moyen:.0f}', r.description] for r in means.itertuples()],
            [1.8 * cm, 1.8 * cm, 2 * cm, 10.8 * cm])]
S += [img(img_clusters, 16, 'Figure 6 — Répertoire moyen de chaque groupe, avec les Blancs et avec les Noirs'),
      box(f'<b>Contrôle de biais</b> : les groupes ne reflètent pas simplement le nombre de parties jouées (test de Kruskal-Wallis, p = {fr(bias["kruskal_parties"]["p_value"], 2)}). Ils diffèrent un peu par l\'Elo (p &lt; 0,001, effet faible : η² = {fr(bias["kruskal_elo"]["eta2"], 3)}). '
          'Les noms décrivent des <b>répertoires d\'ouvertures</b>, pas des traits de personnalité.', 'info'), PageBreak()]

# 7 : algorithmes
S += [P('7. Les algorithmes de classification : concepts et entraînement', 'h1'),
      P('7.1 Pourquoi la cible est la colonne <font face="Courier">winner</font>', 'h2'),
      P('Le sujet demande quelles ouvertures « mènent à la <b>victoire</b> ». La seule colonne qui dit qui a gagné est <font face="Courier">winner</font> : c\'est donc la <b>variable cible</b> (chapitre 2 : identifiant / variables d\'analyse / cible). Elle a 3 valeurs : <i>white</i>, <i>black</i>, <i>draw</i>. Le problème est donc une <b>classification à 3 classes</b>.')]
S += B(['<font face="Courier">victory_status</font> (mat, abandon, temps) n\'est <b>pas</b> la cible : elle décrit <i>comment</i> la partie finit, pas <i>qui</i> gagne. Elle n\'est connue qu\'après la partie, donc elle est aussi exclue des variables d\'entrée.',
        '<font face="Courier">turns</font> et <font face="Courier">moves</font> sont également connues seulement à la fin : les donner au modèle serait une <b>fuite de données</b>. Avec elles, on dépasserait facilement 90 %, mais en « trichant ».'])
S += [P('7.2 Le principe de l\'apprentissage supervisé', 'h2'),
      P('On montre au modèle des parties dont on connaît le résultat (<b>X</b> = les 7 variables, <b>y</b> = <font face="Courier">winner</font>). L\'algorithme ajuste ses <b>paramètres</b> internes pour relier X à y : c\'est l\'<b>entraînement</b> (<font face="Courier">fit</font>). '
        'Les <b>hyperparamètres</b> (profondeur d\'un arbre, régularisation…) sont des réglages choisis <i>avant</i> l\'entraînement ; on les compare par validation croisée.')]
S += [P('7.3 Les algorithmes et leur concept', 'h2'),
      P('Le chapitre 1 du cours cite comme exemples d\'algorithmes de classification : <b>Decision Tree, Random Forest, KNN et Logistic Regression</b>. Le projet en utilise trois, plus une référence.')]
S += [table([['Algorithme', 'Concept (comment il décide)', 'Points forts / faibles'],
             ['<b>Dummy</b>', 'Répond toujours la classe la plus fréquente (« les Blancs gagnent »). Il n\'apprend rien.', 'Sert de <b>référence</b> : un vrai modèle doit faire mieux.'],
             ['<b>Régression logistique</b>', 'Calcule pour chaque résultat un score = somme pondérée des variables, puis le transforme en probabilité. Il prédit la classe la plus probable. Le réglage <i>C</i> limite la taille des poids (régularisation).', 'Simple, rapide, donne des probabilités. Ne capte que des liens « en ligne droite ».'],
             ['<b>Arbre de décision</b>', 'Pose une suite de questions oui/non (« écart d\'Elo ≤ 79 ? »). À chaque nœud, il choisit la question qui sépare le mieux les classes (critère de <b>Gini</b>). La <b>profondeur</b> et la <b>taille minimale des feuilles</b> l\'empêchent d\'apprendre par cœur.', '<b>Très lisible</b> (on peut le dessiner). Un arbre trop profond surapprend.'],
             ['<b>Forêt aléatoire</b>', '150 arbres, chacun entraîné sur un <b>tirage au hasard</b> des parties (bootstrap) et sur un sous-ensemble des variables. La prédiction finale est le <b>vote</b> des arbres.', 'Plus robuste qu\'un arbre seul, mais lente et moins lisible. Peut mémoriser l\'entraînement.']],
            [3.2 * cm, 8 * cm, 5.2 * cm])]
S += [img(img_tree, 15.5, 'Figure 7 — Le vrai arbre du projet : il découpe d\'abord sur l\'écart d\'Elo, ce qui confirme la question 1 (le niveau compte plus que l\'ouverture)')]
_p3 = p3.groupby('modele')[['train_accuracy', 'test_accuracy', 'train_f1_macro', 'test_f1_macro']].mean()
S += [box('<b>Et XGBoost ?</b> XGBoost (et CatBoost) utilisent le <b>boosting</b> : les arbres sont construits <b>l\'un après l\'autre</b>, chacun corrigeant les erreurs du précédent. '
          'Ils ont été testés dans les expériences annexes (phase 3), avec ExtraTrees, sur une <b>autre tâche</b> : prédire le résultat à partir de la position après 10, 20 ou 30 coups (moyenne des 3 horizons ci-dessous).', 'info')]
S += [table([['Algorithme (phase 3)', 'Accuracy entraînement', 'Accuracy test', 'F1 macro test']] +
            [[k, pct(_p3.loc[k, 'train_accuracy'], 0), pct(_p3.loc[k, 'test_accuracy'], 0), fr(_p3.loc[k, 'test_f1_macro'])] for k in ['Logistic Regression', 'Random Forest', 'ExtraTrees', 'XGBoost', 'CatBoost']],
            [5.2 * cm, 3.8 * cm, 3.4 * cm, 4 * cm])]
S += [P('<b>Lecture</b> : XGBoost et CatBoost ont la meilleure <i>accuracy</i>, mais un F1 macro plus bas : ils prédisent surtout les classes fréquentes et ignorent les nulles. Les forêts ont le meilleur F1 macro, mais un énorme écart entre entraînement et test (surapprentissage). '
        'Aucun ne change la conclusion. XGBoost ne figure pas dans les supports du cours ; il n\'a donc pas été retenu pour le livrable principal.')]
S += [P('7.4 Comment se déroule l\'entraînement', 'h2')]
S += B(['<b>1. Séparer</b> les 49 111 parties en entraînement (70 %), validation (15 %) et test (15 %), de façon stratifiée.',
        '<b>2. Prétraiter dans un pipeline</b> : imputation + standardisation des nombres, imputation + One-Hot des catégories. Ces étapes sont ajustées sur l\'entraînement seulement.',
        '<b>3. Tester chaque réglage</b> (31 au total) par <b>validation croisée à 5 plis</b> : l\'entraînement est coupé en 5 ; on apprend sur 4 morceaux, on note sur le 5<super>e</super>, et on recommence 5 fois (figure 8). C\'est <font face="Courier">GridSearchCV</font>.',
        '<b>4. Garder le meilleur réglage</b> de chaque algorithme (meilleur F1 macro moyen), puis le réentraîner sur tout l\'ensemble d\'entraînement.',
        '<b>5. Comparer les 4 algorithmes sur la validation</b> et choisir le gagnant.',
        '<b>6. Noter le gagnant une seule fois sur le test</b> : c\'est la note finale, jamais utilisée pour régler quoi que ce soit (règle d\'or du chapitre 3).'])
S += [img(img_cv, 12, 'Figure 8 — Principe de la validation croisée à 5 plis'), PageBreak()]

# 8
S += [P('8. Modèle 1 — Résultats : prédire le résultat de la partie', 'h1'), P('8.1 Objectif et variables', 'h2'),
      P('On cherche à prédire le <b>résultat d\'une partie</b> : victoire des Blancs, nulle ou victoire des Noirs. C\'est une <b>classification à 3 classes</b>. Le modèle utilise <b>7 variables</b> ; les annotations d’ouverture sont rétrospectives et leur horizon de disponibilité est inconnu :')]
S += B(['Elo des Blancs, Elo des Noirs, différence d\'Elo, Elo moyen (4 variables numériques) ;', 'famille ECO, nom de l\'ouverture, cadence (3 variables catégorielles).'])
S += [P('Le nombre de coups, la façon dont la partie s\'est terminée et les coups joués sont <b>exclus</b> : on ne les connaît qu\'après la partie. Les utiliser serait une <b>fuite de données</b>.'),
      P('8.2 Combien de données pour apprendre ?', 'h2'),
      P('Le découpage est <b>stratifié</b> (<font face="Courier">stratify=y</font>, chapitre 3) : chaque ensemble garde la même proportion de nulles, environ 4 %.')]
cc = meta['class_counts']
S += [table([['Ensemble', 'Part', 'Parties', 'Nulles', 'Rôle'],
             ['Entraînement', '70 %', ent(c['train']), ent(cc['train']['draw']), 'Le modèle apprend'],
             ['Validation', '15 %', ent(c['validation']), ent(cc['validation']['draw']), 'On choisit le meilleur modèle'],
             ['Test', '15 %', ent(c['test']), ent(cc['test']['draw']), 'Note finale, utilisée <b>une seule fois</b>']],
            [3.2 * cm, 1.6 * cm, 2.4 * cm, 2 * cm, 7.2 * cm])]
S += [P('8.3 Les réglages testés pour chaque algorithme', 'h2')]
S += [table([['Modèle', 'Principe', 'Réglages testés', 'Nb'],
             ['Dummy', 'Répond toujours la classe la plus fréquente (« Blancs gagnent »). C\'est la <b>référence à battre</b>.', 'aucun', '1'],
             ['Régression logistique', 'Calcule une probabilité pour chaque résultat', 'C : {0,1 ; 1 ; 10} × équilibrage des classes oui/non', '6'],
             ['Arbre de décision', 'Pose une suite de questions simples (« l\'écart d\'Elo dépasse-t-il 100 ? »)', 'profondeur : {4, 6, 8} × taille de feuille : {20, 100} × équilibrage', '12'],
             ['Forêt aléatoire', '150 arbres de décision qui votent ensemble', 'taille de feuille : {5, 20, 50} × profondeur : {10, illimitée} × équilibrage', '12']],
            [3.3 * cm, 5.6 * cm, 6.3 * cm, 1.2 * cm])]
S += [P('Soit <b>31 configurations</b>, chacune évaluée par <b>validation croisée stratifiée à 5 plis</b> sur l\'entraînement : 155 entraînements au total. On garde le meilleur réglage de chaque modèle, puis on compare les modèles sur la validation.')]
S += [box(f'<b>Pourquoi pas l\'accuracy pour choisir ?</b> L\'accuracy est le pourcentage de bonnes réponses. Avec des classes déséquilibrées, elle est <b>trompeuse</b> : le Dummy, qui répond toujours « Blancs », atteint déjà <b>{pct(val.loc["Dummy","accuracy"],0)}</b> sans rien comprendre, et un modèle qui ne prédit jamais de nulle n\'est presque pas pénalisé. '
          'Le chapitre 3 recommande alors le <b>F1-score</b>, qui équilibre précision et rappel. On utilise le <b>F1 macro</b>, qui donne le même poids aux 3 classes, nulles comprises.', 'warn'), PageBreak()]
S += [P('8.4 Résultats et choix du gagnant', 'h2')]
gap = meta['ecart_train_validation_f1']
S += [table([['Modèle', 'F1 entraînement', 'F1 validation', 'Écart', 'Accuracy validation']] +
            [[('<b>' + FR_MODEL[m] + ' (retenu)</b>') if m == best else FR_MODEL[m], fr(trn.loc[m, 'f1_macro']), fr(val.loc[m, 'f1_macro']), fr(gap.get(m, 0)), pct(val.loc[m, 'accuracy'])] for m in models],
            [5 * cm, 2.9 * cm, 2.9 * cm, 2 * cm, 3.6 * cm])]
S += [Spacer(1, 10), img(img_models, 13, 'Figure 9 — F1 macro en entraînement et en validation : la forêt aléatoire surapprend')]
S += B([f'La <b>forêt aléatoire</b> apprend par cœur l\'entraînement (F1 {fr(trn.loc["Random Forest","f1_macro"],2)}) sans faire mieux sur des données nouvelles ({fr(val.loc["Random Forest","f1_macro"],2)}). Ce grand écart est le signe d\'alerte du <b>surapprentissage</b> décrit au chapitre 3 : on l\'écarte.',
        f'L\'<b>arbre de décision</b> obtient le meilleur F1 en validation ({fr(val.loc[best,"f1_macro"])}) avec un écart quasi nul ({fr(gap[best])}) : il <b>généralise bien</b>. C\'est le modèle retenu (profondeur {meta["details"][best]["best_params"].get("model__max_depth")}, au moins {meta["details"][best]["best_params"].get("model__min_samples_leaf")} parties par feuille).'])
S += [box(f'<b>Pourquoi l\'arbre de décision a gagné</b><br/>'
          f'1. <b>Meilleur F1 macro en validation</b> ({fr(val.loc[best,"f1_macro"])}), le critère fixé à l\'avance.<br/>'
          f'2. <b>Écart limité</b> : entraînement − validation de {fr(gap[best])}, contre {fr(gap["Random Forest"])} pour la forêt aléatoire ; cela ne garantit pas la généralisation.<br/>'
          f'3. <b>Lisible</b> : on peut dessiner ses règles (figure 7) et les expliquer.<br/>'
          f'<i>Honnêtement</i>, la régression logistique est presque à égalité ({fr(val.loc["Logistic Regression","f1_macro"])}) : les deux modèles se valent. La forêt aléatoire, souvent présentée comme « la meilleure », est ici la moins bonne en validation (accuracy {pct(val.loc["Random Forest","accuracy"])}) car elle mémorise l\'entraînement.', 'ok')]
S += [P('8.5 Évaluation finale sur le test', 'h2')]
S += [table([['Métrique (chapitre 3)', 'Valeur test', 'Lecture'],
             ['Accuracy', pct(test.accuracy), 'part de bonnes réponses'],
             ['F1 macro', fr(test.f1_macro), f'contre {fr(val.loc["Dummy","f1_macro"],2)} pour le Dummy : le modèle bat le hasard'],
             ['Précision / rappel macro', f'{fr(test.precision_macro)} / {fr(test.recall_macro)}', 'moyenne sur les 3 classes'],
             ['ROC-AUC (macro)', fr(test.roc_auc_ovr_macro), 'capacité à classer les parties, sans choisir de seuil'],
             ['Spécificité « nulle »', fr(test.specificite_draw), 'aucune partie non nulle n\'est prise pour une nulle'],
             ['Joueurs jamais vus', fr(unseen.f1_macro.iloc[0]) if len(unseen) else '—', f'F1 sur les {ent(c["test_joueurs_inconnus"])} parties du test dont les deux joueurs sont absents de l\'entraînement']],
            [4.4 * cm, 3 * cm, 9 * cm])]
S += [img(img_eval, 16, 'Figure 10 — Matrice de confusion et courbes précision-rappel sur le test'),
      box('<b>Limite honnête</b> : le modèle ne prédit <b>jamais</b> de nulle. Elles ne représentent que 4 % des parties, et l\'Elo ou l\'ouverture ne suffisent pas à les annoncer. C\'est pourquoi le cours conseille la <b>courbe précision-rappel</b> pour les classes rares : elle montre clairement cette difficulté, que l\'accuracy cacherait.', 'warn'),
      PageBreak()]
S += [P('8.6 Quelles variables comptent ? (importance par permutation)', 'h2'),
      P('On mélange au hasard une variable dans le test, sans toucher aux autres, et on mesure la perte de F1 macro. Si le score ne bouge pas, le modèle n\'utilisait pas cette variable.')]
S += [img(img_imp, 13, 'Figure 11 — Importance des variables : seul l\'écart d\'Elo compte vraiment')]
S += [box(f'<b>Lecture</b> : mélanger l\'écart d\'Elo fait perdre <b>{fr(imp["elo_diff"])}</b> de F1 macro. Mélanger la famille ECO ({fr(imp["eco_family"])}), le nom de l\'ouverture ({fr(imp["opening_family"])}) ou la cadence ({fr(imp["increment_code"])}) ne change rien : la famille ECO et le nom de l\'ouverture ne sont <b>jamais utilisés</b> par l\'arbre. '
          'Le modèle arrive par une autre voie à la même conclusion que la question 1 : <b>c\'est la différence de niveau, et non l\'ouverture, qui annonce le vainqueur</b>.', 'ok')]
S += [P('8.7 Le modèle fonctionne-t-il à tous les niveaux ?', 'h2'),
      P('On découpe le test selon l\'Elo moyen des deux joueurs. La colonne « Référence » donne l\'accuracy d\'un modèle qui répondrait toujours la classe la plus fréquente de ce niveau.')]
S += [table([['Niveau (Elo moyen)', 'Parties test', 'Accuracy', 'Référence', 'F1 macro', 'Nulles']] +
            [[r.niveau.replace('<', '&lt;'), ent(r.n), pct(r.acc), pct(r.maj), fr(r.f1), pct(r.nul)] for r in lvl_perf.itertuples()],
            [3.6 * cm, 2.6 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 3 * cm])]
_best_lv = lvl_perf.loc[lvl_perf.acc.idxmax()]; _worst_lv = lvl_perf.loc[lvl_perf.acc.idxmin()]
S += [P(f'Le modèle bat la référence à <b>tous les niveaux</b>. Il est le plus fiable en {_best_lv.niveau.replace("<", "&lt;")} ({pct(_best_lv.acc)}) et le moins fiable en {_worst_lv.niveau.replace("<", "&lt;")} ({pct(_worst_lv.acc)}). '
        'Chez les joueurs forts, les nulles sont plus fréquentes et le modèle ne sait pas les prédire, ce qui fait baisser son score. Le résultat reste donc <b>cohérent d\'un niveau à l\'autre</b> : il ne repose pas sur une seule tranche de joueurs.'), PageBreak()]

# 9 : reconnaissance ECO
S += [P('9. Modèle 2 — Reconnaître l\'ouverture à partir des premiers coups', 'h1'),
      box('<b>Attention : ce n\'est pas une amélioration du modèle 1.</b> Le modèle 1 répond à « qui va gagner ? » et plafonne vers 57 %, car l\'issue dépend des erreurs des joueurs. '
          'Le modèle 2 répond à une <b>autre question</b> : « à quelle famille d\'ouverture (A à E) appartient cette partie ? ». La famille ECO est <b>définie par les coups d\'ouverture</b> : l\'information est réellement présente dans les données, d\'où un score élevé et légitime.', 'warn'),
      P('9.1 Les deux modèles côte à côte', 'h2')]
S += [table([['', 'Modèle 1 : résultat', 'Modèle 2 : ouverture'],
             ['Question', 'Qui va gagner ?', 'Quelle famille ECO (A à E) ?'],
             ['Cible', 'Blancs / nulle / Noirs (3 classes)', 'A, B, C, D, E (5 classes)'],
             ['Entrées', 'Elo, ouverture, cadence', f'Les {EH} premiers demi-coups'],
             ['Accuracy test', pct(test.accuracy), f'<b>{pct(eco_best.accuracy)}</b>'],
             ['F1 macro test', fr(test.f1_macro), f'<b>{fr(eco_best.f1_macro)}</b>']], [3.4 * cm, 6.5 * cm, 6.5 * cm])]
S += [P('9.2 Données et découpage chronologique', 'h2'),
      P('On utilise les 3 fichiers PGN Lichess ; les parties de moins de 10 demi-coups sont écartées. Le découpage est <b>chronologique</b> : on apprend sur le passé et on teste sur le futur, ce qui est plus exigeant qu\'un tirage au hasard.')]
S += [table([['Ensemble', 'Mois', 'Parties', 'Rôle'],
             ['Entraînement', 'août 2026', ent(eco_audit['08']['accepted']), 'Le modèle apprend'],
             ['Validation', 'septembre 2026', ent(eco_audit['09']['accepted']), 'Choix du modèle et du nombre de coups'],
             ['Test', 'octobre 2026', ent(eco_audit['10']['accepted']), 'Note finale, utilisée <b>une seule fois</b>']], [3.2 * cm, 3.4 * cm, 2.4 * cm, 7.4 * cm])]
S += [P('9.3 Variables, modèles et règle anti-fuite', 'h2')]
S += B(['<b>Variables</b> : un coup par colonne (<font face="Courier">ply_1 = e2e4</font>, <font face="Courier">ply_2 = e7e5</font>…), encodé en <b>One-Hot</b> (une colonne 0/1 par coup possible à chaque position).',
        '<b>Anti-fuite</b> : le code ECO et le nom de l\'ouverture ne sont <b>jamais</b> donnés en entrée ; ils servent uniquement de cible.',
        '<b>4 approches</b> : Dummy (famille la plus fréquente), table de correspondance (« cette suite de coups a donné le plus souvent la famille X »), régression logistique et ExtraTrees (forêt d\'arbres).',
        '<b>5 horizons</b> testés : 2, 4, 6, 8 et 10 demi-coups, soit 20 combinaisons.',
        f'<b>Sélection</b> sur le F1 macro de septembre : régression logistique, {EH} demi-coups (F1 validation {fr(eco_frozen["validation_f1_macro"])}). Le modèle est ensuite <b>figé</b> par une empreinte de fichier (SHA-256), puis évalué une seule fois sur octobre.'])
S += [img(img_eco, 16, 'Figure 12 — À gauche : la table de correspondance s\'effondre quand les suites de coups deviennent uniques, alors que la régression logistique généralise. À droite : erreurs du modèle retenu sur octobre')]
S += [KeepTogether([P('9.4 Résultats sur le test (octobre)', 'h2'),
      table([['Famille', 'Parties test', 'Précision', 'Rappel']] + [[f'{k} — {d}', ent(eco_cls.loc[k, 'n']), pct(eco_cls.loc[k, 'precision'], 0), pct(eco_cls.loc[k, 'recall'], 0)]
             for k, d in zip('ABCDE', ['flanc', 'semi-ouvertes', 'ouvertes', 'fermées', 'indiennes'])], [6.4 * cm, 3.4 * cm, 3.3 * cm, 3.3 * cm])])]
S += [box(f'<b>Réponse</b> : avec seulement les {EH} premiers demi-coups, la régression logistique reconnaît la famille d\'ouverture dans <b>{pct(eco_best.accuracy)}</b> des cas (F1 macro {fr(eco_best.f1_macro)}), contre {pct(eco_dummy.accuracy)} pour le Dummy. '
          f'La famille E, rare ({ent(eco_cls.loc["E", "n"])} parties), est la moins bien reconnue (rappel {pct(eco_cls.loc["E", "recall"], 0)}). Le déséquilibre peut contribuer à cette difficulté.', 'ok'),
      PageBreak()]

# 9
S += [P('10. Correspondance avec le cours', 'h1'), P('La partie 5 couvre les chapitres 1 à 5, dont classification et régression. La régression ne correspond pas à la cible catégorielle ; le chapitre spécifique au clustering n’est pas fourni.')]
S += [table([['Chapitre', 'Notion du cours', 'Dans le projet'],
             ['1', 'Processus KDD (5 étapes)', 'Structure de chess_project.py et du notebook'],
             ['1', 'Sélection des données', 'Décodage PGN avec python-chess + CSV historique'],
             ['1', 'Discrétisation', '5 niveaux d\'Elo'],
             ['1', 'Évaluation : validité, intérêt, interprétation', 'Vérification des motifs sur deux sources, conclusions rédigées'],
             ['2', 'Types et rôles des variables', 'Identifiants écartés, cible winner, 7 variables d\'analyse'],
             ['2', 'Diagnostic : dimensions, types, manquants, doublons, statistiques', 'diagnostic_qualite.csv, shape, info, describe'],
             ['2', '6 dimensions de la qualité', 'Dates arrondies détectées (exactitude)'],
             ['2', 'Doublons et incohérences par règles écrites', 'Audit de nettoyage compté étape par étape'],
             ['2', 'Valeurs aberrantes (IQR)', 'Comptées et classées valeurs réelles, donc conservées'],
             ['2', 'Valeurs manquantes', 'Aucune dans les colonnes utiles ; imputation médiane / mode dans le pipeline'],
             ['2', 'Encodage One-Hot, standardisation, pipeline', 'ColumnTransformer ajusté sur l\'entraînement seul'],
             ['2', 'Fuite de données', 'Variables d\'après-partie exclues ; séparer avant de prétraiter'],
             ['3', 'Échantillonnage stratifié, train / validation / test', '70 / 15 / 15 avec stratify=y'],
             ['3', 'Biais d\'échantillonnage', 'Échantillons non aléatoires documentés dans les limites'],
             ['3', 'Surapprentissage', 'Écart train / validation ; forêt aléatoire écartée'],
             ['3', 'Matrice de confusion, accuracy, précision, rappel, spécificité, F1', 'Toutes calculées, par classe et en macro'],
             ['3', 'ROC-AUC et courbe précision-rappel', 'AUC et AP par classe ; courbes tracées'],
             ['4', 'Decision Tree, Random Forest, Logistic Regression', 'Section 7 : concepts, entraînement, comparaison'],
             ['3', 'Validation et test séparés, test utilisé une fois', 'Modèle 2 : août / septembre / octobre, modèle figé avant le test']],
            [1.8 * cm, 6.6 * cm, 8 * cm])]
S += [PageBreak()]

# 10
S += [P('11. Limites et conclusion', 'h1'), P('11.1 Limites', 'h2')]
S += B(['<b>Échantillons non aléatoires</b> : les fichiers PGN contiennent les premières minutes de chaque mois, avec au plus 20 parties par joueur. Les parties très rapides (bullet) y dominent. C\'est un <b>biais de sélection</b> au sens du chapitre 3.',
        '<b>Associations, pas causes</b> : contrôler l\'Elo ne neutralise ni la cadence, ni la préparation des joueurs, ni le fait qu\'un même joueur apparaisse dans plusieurs parties.',
        '<b>Dates partiellement arrondies</b> dans le CSV historique, donc non utilisées.',
        '<b>Nulles non détectées</b> sur le test : cela ne prouve pas leur imprévisibilité.'])
S += [P('11.2 Conclusion', 'h2'),
      P(f'Le projet a appliqué toute la démarche KDD sur <b>{ent(n_clean)} parties</b>, dont 30 000 décodées depuis le format PGN. Les données ont été diagnostiquées puis nettoyées par des règles explicites. Une anomalie de qualité (dates arrondies) a été détectée et écartée.'),
      box(f'<b>1. Ouvertures</b> : aucune association reproductible identifiée ; cela ne prouve pas une absence d’effet causal.<br/><br/>'
          f'<b>2. Profils</b> : {int(chosen.k)} répertoires descriptifs ; silhouette {fr(chosen.silhouette)} et stabilité ARI {fr(chosen.stabilite_ari_moyenne)}.<br/><br/>'
          f'<b>3. Résultat</b> : en validation, F1 macro de l’arbre {fr(val.loc[best,"f1_macro"])} contre {fr(val.loc["Dummy","f1_macro"])} pour Dummy. Sur le test, aucune nulle détectée. L’horizon de disponibilité des annotations d’ouverture est inconnu.<br/><br/>'
          f'<b>4. Famille ECO</b> : accuracy {pct(eco_best.accuracy)} sur octobre ; des joueurs apparaissent dans plusieurs périodes et les annotations ne sont pas vérifiées indépendamment.', 'ok'),
      P('11.3 Recommandations', 'h2')]
S += [table([['Pour qui', 'Recommandation', 'Appui dans nos résultats'],
             ['Joueur', 'Choisir une ouverture qu\'on <b>comprend et maîtrise</b>, plutôt qu\'une ouverture « réputée gagnante ».', 'Aucune ouverture ne surperforme de façon fiable à niveau égal (section 5).'],
             ['Joueur débutant', 'Travailler en priorité les <b>parties avec les Noirs</b> : c\'est là que l\'écart est le plus coûteux.', f'Les Blancs dépassent l\'Elo de {fr(wadv.iloc[0])} sous 1200 (figure 4).'],
             ['Entraîneur', 'Juger une ouverture avec la <b>surperformance</b> (corrigée par l\'Elo), jamais avec le taux de victoire brut.', 'Le taux brut reflète le niveau des joueurs qui la choisissent.'],
             ['Plateforme (Lichess…)', 'Proposer du contenu selon le <b>profil de répertoire</b> du joueur, et étiqueter automatiquement l\'ouverture d\'une partie.', f'{int(chosen.k)} profils stables ; modèle ECO à {pct(eco_best.accuracy)}.'],
             ['Tous', 'Ne pas promettre de <b>prédire le vainqueur</b> avant la partie.', f'Accuracy observée {pct(test.accuracy, 0)} ; aucune nulle détectée sur ce test.']],
            [3 * cm, 7.4 * cm, 6 * cm])]
S += [KeepTogether([P('11.4 Pistes d\'amélioration', 'h2'),
      P('Tirer un échantillon <b>aléatoire</b> sur une archive mensuelle complète (stratifié par cadence et par niveau), analyser chaque cadence séparément, et ajouter des variables connues avant la partie (historique du joueur, régularité de son répertoire).')]), Spacer(1, 18)]

# Annexe
S += [P('Annexe — Fichiers du projet et exécution', 'h1')]
S += [table([['Fichier', 'Rôle'],
             ['data/lichess_recent/*.pgn', '30 000 parties brutes au format PGN'], ['data/games.csv', 'Parties historiques 2016-2017 (tableau)'],
             ['chess_project.py', 'Programme principal : tout le processus KDD'], ['Projet_Echecs_Pas_a_Pas.ipynb', '<b>Notebook pas à pas</b> : nettoyage, préparation et modèles codés cellule par cellule'], ['Chess_Data_Mining_Complet.ipynb', 'Notebook résumé (relit les résultats du pipeline)'],
             ['outputs/', 'Tous les tableaux de résultats (CSV)'], ['models/', 'Modèles entraînés (.joblib)'],
             ['docs/RAPPORT.md, docs/AUDIT_CONFORMITE_COURS.md', 'Rapport technique et audit de conformité au cours'],
             ['app.py, lancer_app.cmd', 'Application web de consultation (Streamlit)'], ['tests/', 'Tests automatiques (62 tests)'],
             ['experiments/', 'Explorations complémentaires (annexes, hors du sujet principal)']], [7 * cm, 9.4 * cm])]
S += [P('Commandes (PowerShell, depuis le dossier du projet)', 'h2')]
cmd = Table([[Paragraph('.\\.venv\\Scripts\\python.exe chess_project.py   # tout le pipeline (environ 15 min)<br/>'
                        '.\\.venv\\Scripts\\python.exe write_report.py    # régénère le rapport technique<br/>'
                        '.\\.venv\\Scripts\\python.exe -m pytest          # vérifie le code (62 tests)<br/>'
                        '.\\lancer_app.cmd                               # ouvre l\'application', ParagraphStyle('code2', fontName='Courier', fontSize=8.5, leading=12))]], colWidths=[16.4 * cm])
cmd.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F4F6F7')), ('BOX', (0, 0), (-1, -1), .5, colors.HexColor('#C9D6E3')), ('LEFTPADDING', (0, 0), (-1, -1), 10), ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 6)]))
S += [cmd]

# ---------- mise en page ----------
def on_main(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(ACCENT); canvas.setLineWidth(.6); canvas.line(2.3 * cm, A4[1] - 1.5 * cm, A4[0] - 2.3 * cm, A4[1] - 1.5 * cm)
    canvas.setFont('Body', 8.5); canvas.setFillColor(GREY)
    canvas.drawString(2.3 * cm, A4[1] - 1.3 * cm, 'Parties d\'échecs : ouvertures et profils de joueurs — Équipe 02')
    canvas.drawRightString(A4[0] - 2.3 * cm, 1.2 * cm, f'{doc.page}')
    canvas.drawString(2.3 * cm, 1.2 * cm, 'Module Data Mining · 2026-2027')
    canvas.restoreState()

def on_cover(canvas, doc):
    canvas.saveState(); canvas.setFillColor(NAVY); canvas.rect(0, A4[1] - 1.2 * cm, A4[0], 1.2 * cm, fill=1, stroke=0)
    canvas.setFillColor(ACCENT); canvas.rect(0, 0, A4[0], .6 * cm, fill=1, stroke=0); canvas.restoreState()

out = ROOT / 'docs/Rapport_Projet_Echecs_Equipe02.pdf'
doc = BaseDocTemplate(str(out), pagesize=A4, leftMargin=2.3 * cm, rightMargin=2.3 * cm, topMargin=2 * cm, bottomMargin=1.9 * cm,
                      title='Parties d\'échecs : ouvertures et profils de joueurs', author='Équipe 02 — EL BEHJA Nouha, GARTITE Yassine', subject='Projet Data Mining 2026-2027')
frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id='f')
doc.addPageTemplates([PageTemplate('cover', [frame], onPage=on_cover), PageTemplate('main', [frame], onPage=on_main)])
doc.build(S)
print(out)
