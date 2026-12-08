"""Shared lexical helpers for multi-page retrieval (Phase 1): folding, tokens, topics.

Official pages are often in another language than the guide (Portuguese pages for an
English guide). A lexical retriever cannot match "opening hours" with "horário" by
itself, so each claim type has a small hand-written list of topic words in English,
Portuguese, Spanish, French, Italian, and German. The lists are used to expand a
claim's query (`retrieval`) and to pick relevant links (`site_crawl`). They are not a
translation: words outside the lists still only match themselves.
"""

import re
import unicodedata

_AMPM = re.compile(r"\b(\d{1,2})(?:[:.h](\d{2}))?\s*([ap])\.?\s?m\b\.?")
_TOKEN = re.compile(r"[a-z]+|\d+")

STOPWORDS = frozenset(
    """
    a an and are as at be by for from in into is it its of on or that the this to with
    o os as da das de do dos e em na nas no nos um uma para por com ao aos que se ou
    el la los las del en y un una con al lo
    le les des du et un une avec au aux pour sur
    il lo gli di dei della e con per
    der die das den dem und mit von zu im am
    """.split()
)


def fold(text: str) -> str:
    """Lower case without accents: "Horários" -> "horarios"."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def _to_24h(match: re.Match[str]) -> str:
    hour, minute, half = int(match.group(1)), match.group(2) or "00", match.group(3)
    if half == "p" and hour < 12:
        hour += 12
    elif half == "a" and hour == 12:
        hour = 0
    return f" {hour}:{minute} "


def _stem(token: str) -> str:
    """A very light plural strip, shared by every language: "bilhetes" -> "bilhete"."""
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Folded word and number tokens, without stopwords.

    Numbers lose leading zeros ("09:00" -> "9", "0") and "7pm" becomes "19", "0", so
    times written in different styles share tokens.
    """
    tokens = []
    for token in _TOKEN.findall(_AMPM.sub(_to_24h, fold(text))):
        if token.isdigit():
            tokens.append(str(int(token)) if len(token) <= 6 else token)
        elif len(token) > 1 and token not in STOPWORDS:
            tokens.append(_stem(token))
    return tokens


def _terms(words: str) -> frozenset[str]:
    return frozenset(tokenize(words))


DAY_WORDS = _terms(
    """
    monday tuesday wednesday thursday friday saturday sunday weekday weekdays weekend
    segunda terca quarta quinta sexta sabado domingo feira
    lunes martes miercoles jueves viernes
    lundi mardi mercredi jeudi vendredi samedi dimanche
    lunedi martedi mercoledi giovedi venerdi sabato
    montag dienstag mittwoch donnerstag freitag samstag sonntag
    """
)
MONTH_WORDS = _terms(
    """
    january february march april may june july august september october november december
    janeiro fevereiro marco abril maio junho julho agosto setembro outubro novembro dezembro
    enero febrero marzo mayo junio julio septiembre octubre noviembre diciembre
    janvier fevrier mars avril mai juin juillet aout septembre octobre novembre decembre
    """
)
DATE_WORDS = DAY_WORDS | MONTH_WORDS

_HOURS = _terms(
    """
    hours hour opening open opens schedule timetable daily every day last entry admission
    horario horarios aberto aberta abertura abre diariamente todos dias ultima entrada
    abierto apertura cada
    horaire horaires ouvert ouverture tous jours
    orari orario aperto apertura giorni
    offnungszeiten geoffnet taglich
    """
)
_CLOSURE = _terms(
    """
    closed closing close closure holiday holidays except
    encerrado encerra encerramento fechado fecha feriado feriados exceto excepto
    cerrado cierra festivo festivos
    ferme fermeture feries sauf
    chiuso chiusura festivi
    geschlossen ruhetag feiertag
    """
)
_RESERVATION = _terms(
    """
    reservation reservations reserve booking book advance ticket tickets online buy
    reserva reservas reservar marcacao marcar antecedencia bilhete bilhetes comprar grupo grupos
    entradas
    billet billets billetterie
    prenotazione biglietti
    reservierung buchen
    """
)
_PRICING = _terms(
    """
    price prices admission ticket tickets fee fees free entry cost eur euro euros
    preco precos bilhete bilhetes entrada gratis gratuito gratuita tarifa tarifas desconto
    precio precios
    prix tarif tarifs gratuit
    prezzo prezzi biglietto gratuito
    preis preise eintritt
    """
)

# Query expansion per claim type (the pipeline's types and the evaluation's pricing).
TOPIC_TERMS: dict[str, frozenset[str]] = {
    "opening_hours": _HOURS | DAY_WORDS,
    "closure": _CLOSURE | DAY_WORDS | _HOURS,
    "reservation": _RESERVATION,
    "admission_pricing": _PRICING,
}

# Link words for pages with visitor information, beyond the topic words.
_VISIT = _terms(
    """
    visit visiting visitor visitors plan info information faq faqs practical
    visitar visita visitante informacao informacoes pratica perguntas frequentes
    visitas informacion practica preguntas
    visiter visite infos pratique
    visitare informazioni
    besuch besucher
    """
)
# Topic words too generic to make a link relevant on their own.
_GENERIC = _terms(
    """
    every day todos dias cada tous jours giorni online buy comprar last free except exceto
    excepto sauf grupo grupos open close
    """
)
LINK_TERMS: frozenset[str] = (
    frozenset().union(*TOPIC_TERMS.values(), _VISIT) - DATE_WORDS - _GENERIC
)
