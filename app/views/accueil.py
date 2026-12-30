"""Page Accueil — explique le projet à une personne qui ne connaît pas le domaine."""

from __future__ import annotations

import streamlit as st

from app.client.api_client import ApiError
from app.components.ui import cached_health, health_strip


STEPS = """
<div class="section-title">Le trajet d'un paiement</div>
<div class="steps">
  <div>
    <img src="/app/static/etape1.svg" alt="">
    <b><em>1.</em>Il arrive</b><p>Le paiement est envoyé au système avec son montant et ses caractéristiques.</p>
  </div>
  <div>
    <img src="/app/static/etape2.svg" alt="">
    <b><em>2.</em>Il est comparé</b><p>Le modèle a étudié des paiements passés, dont de vraies fraudes. Il cherche des ressemblances.</p>
  </div>
  <div>
    <img src="/app/static/etape3.svg" alt="">
    <b><em>3.</em>Il reçoit une note</b><p>De 0 à 100. À partir de 50, une alerte est créée. En dessous, le paiement est jugé normal.</p>
  </div>
  <div>
    <img src="/app/static/etape4.svg" alt="">
    <b><em>4.</em>Une personne tranche</b><p>Elle confirme la fraude ou signale une fausse alerte, et écrit pourquoi.</p>
  </div>
</div>
"""


def render_accueil() -> None:
    st.markdown(
        """
<div class="hero"><div>
  <h1>Une carte ne ressemble pas aux autres</h1>
  <p>FraudGuard lit chaque paiement par carte, lui donne une note de risque de 0 à 100,
  puis présente les plus étranges à une personne. C'est elle qui décide.</p>
</div></div>
""",
        unsafe_allow_html=True,
    )
    pages = st.session_state.get("pages") or {}
    if pages:
        st.write("")
        c1, c2, c3 = st.columns(3)
        c1.page_link(pages["dashboard"], label="Voir les résultats", width="stretch")
        c2.page_link(pages["alertes"], label="Vérifier une alerte", width="stretch")
        c3.page_link(pages["fichier"], label="Analyser un fichier", width="stretch")

    st.markdown(STEPS, unsafe_allow_html=True)

    st.markdown(
        """
<div class="section-title">Est-ce que ça marche ?</div>
<p class="section-note">Test du modèle principal sur 42 721 paiements qu'il n'avait jamais vus, dont 74 vraies fraudes.</p>
<div class="figures">
  <div class="cool"><strong>60 sur 74</strong><span>fraudes trouvées</span><small>Soit environ 8 sur 10</small></div>
  <div class="hot"><strong>14 sur 74</strong><span>fraudes manquées</span><small>L'outil aide, il ne garantit rien</small></div>
  <div><strong>6</strong><span>fausses alertes</span><small>Sur 42 647 paiements normaux</small></div>
</div>
<div class="section-title">Les mots à connaître</div>
<dl class="words">
  <div><dt>Note de risque</dt><dd>Un classement de 0 à 100. Ce n'est pas un pourcentage : 99 ne veut pas dire « 99 % de chances de fraude ».</dd></div>
  <div><dt>Alerte</dt><dd>Un paiement que le modèle trouve suspect. Ce n'est pas encore une fraude prouvée.</dd></div>
  <div><dt>Fausse alerte</dt><dd>Un paiement signalé à tort. Les spécialistes disent « faux positif ».</dd></div>
  <div><dt>Fraude manquée</dt><dd>Une vraie fraude que le modèle a laissée passer. On dit aussi « faux négatif ».</dd></div>
</dl>
""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">État du système</div>', unsafe_allow_html=True)
    try:
        health_strip(cached_health())
    except ApiError:
        health_strip(None)
