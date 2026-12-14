"""Previsione per UN prodotto in UNA data.

Esempio:
    python predict.py --prodotto "QTY_1_1" --data 2019-01-15

Regole oneste:
- il modello si addestra solo con dati PRIMA della data richiesta;
- se la data è nel passato, la quantità vera non viene usata per prevederla;
- se la data è oltre l'ultimo giorno disponibile, si procede giorno per
  giorno usando le previsioni precedenti come storico provvisorio;
- la baseline è la quantità (vera o prevista) di 7 giorni prima;
- l'intervallo prudente usa gli errori osservati nell'ultimo anno prima
  della data richiesta (quantili 10% e 90% dei residui, se calcolabili).
"""
import argparse
import difflib

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from train import FEATURES, prepara


def _feature_row(data, prodotto, prodotto_id, promo, storico):
    """storico: Series indicizzata per data, solo giorni < data."""
    def valore(giorni_prima):
        giorno = data - pd.Timedelta(days=giorni_prima)
        return storico.get(giorno, float("nan"))

    ultimi_7 = storico.loc[data - pd.Timedelta(days=7):data - pd.Timedelta(days=1)]
    ultimi_28 = storico.loc[data - pd.Timedelta(days=28):data - pd.Timedelta(days=1)]
    media_7 = ultimi_7.mean() if len(ultimi_7) == 7 else float("nan")
    media_28 = ultimi_28.mean() if len(ultimi_28) == 28 else float("nan")
    return {
        "giorno_settimana": data.weekday(),
        "mese": data.month,
        "promo": promo,
        "lag_7": valore(7),
        "lag_28": valore(28),
        "media_7": media_7,
        "media_28": media_28,
        "tendenza": media_7 - media_28,
        "prodotto_id": prodotto_id,
    }


def prevedi(df_grezzo, prodotto, data, promo=0):
    df_grezzo = df_grezzo.copy()
    df_grezzo["data"] = pd.to_datetime(df_grezzo["data"])
    if "promo" not in df_grezzo:
        df_grezzo["promo"] = 0
    prodotti = sorted(df_grezzo["prodotto"].astype(str).unique())
    if prodotto not in prodotti:
        simili = difflib.get_close_matches(prodotto, prodotti, n=5)
        suggerimenti = ", ".join(simili) if simili else ", ".join(prodotti[:5])
        raise ValueError(
            f"Prodotto '{prodotto}' non trovato. Forse intendevi: {suggerimenti}. "
            "Controlla il nome esatto nella colonna prodotto di dati.csv."
        )
    data = pd.Timestamp(data).normalize()
    primo = df_grezzo["data"].min()
    ultimo = df_grezzo["data"].max()
    if data <= primo + pd.Timedelta(days=28):
        raise ValueError(
            f"Data troppo presto: servono almeno 28 giorni di storico prima. "
            f"I dati iniziano il {primo.date()}, scegli una data dopo il "
            f"{(primo + pd.Timedelta(days=28)).date()}."
        )

    # Training solo prima della data richiesta: niente leakage dal futuro.
    df = prepara(df_grezzo[df_grezzo["data"] < data])
    if len(df) < 100:
        raise ValueError("Storico insufficiente prima della data richiesta.")
    prodotto_id = int(df.loc[df["prodotto"] == prodotto, "prodotto_id"].iloc[0])
    modello = HistGradientBoostingRegressor(random_state=42)
    modello.fit(df[FEATURES], df["quantita"])

    # Intervallo prudente: residui sull'ultimo anno prima della data,
    # modello addestrato solo prima di quell'anno (se possibile).
    intervallo = None
    inizio_val = data - pd.Timedelta(days=365)
    train_val = df[df["data"] < inizio_val]
    val = df[(df["data"] >= inizio_val) & (df["prodotto"] == prodotto)]
    if len(train_val) >= 100 and len(val) >= 30:
        modello_val = HistGradientBoostingRegressor(random_state=42)
        modello_val.fit(train_val[FEATURES], train_val["quantita"])
        residui = val["quantita"] - modello_val.predict(val[FEATURES]).clip(min=0)
        intervallo = (float(residui.quantile(0.10)), float(residui.quantile(0.90)))

    # Storico del prodotto: valori veri prima della data; oltre l'ultimo
    # giorno disponibile si aggiungono le previsioni, un giorno alla volta.
    serie = (df_grezzo[df_grezzo["prodotto"] == prodotto]
             .sort_values("data").set_index("data")["quantita"].astype(float))
    storico = serie[serie.index < data].copy()
    giorno = min(data, ultimo + pd.Timedelta(days=1))
    previsione = baseline = None
    while giorno <= data:
        riga = _feature_row(giorno, prodotto, prodotto_id,
                            promo if giorno == data else 0, storico)
        if pd.isna(list(riga.values())).any():
            raise ValueError(
                f"Storico incompleto per prevedere il {giorno.date()}: "
                "mancano giorni nei 28 precedenti. Controlla i buchi in dati.csv."
            )
        previsione = float(modello.predict(pd.DataFrame([riga])[FEATURES]).clip(min=0)[0])
        baseline = float(riga["lag_7"])
        if giorno == data:
            break
        storico.loc[giorno] = previsione
        giorno += pd.Timedelta(days=1)

    risultato = {
        "prodotto": prodotto,
        "data": data.date().isoformat(),
        "previsione": round(previsione, 1),
        "baseline": round(baseline, 1),
        "ultimo_giorno_dati": ultimo.date().isoformat(),
        "oltre_i_dati": bool(data > ultimo),
    }
    if intervallo is not None:
        risultato["intervallo_prudente"] = (
            round(max(0.0, previsione + intervallo[0]), 1),
            round(max(0.0, previsione + intervallo[1]), 1),
        )
    return risultato


def main():
    parser = argparse.ArgumentParser(
        description="Previsione per un prodotto in una data specifica.")
    parser.add_argument("--prodotto", required=True,
                        help='nome esatto nella colonna prodotto, es. "QTY_1_1"')
    parser.add_argument("--data", required=True,
                        help="data da prevedere, formato AAAA-MM-GG, es. 2019-01-15")
    parser.add_argument("--dati", default="dati.csv", help="CSV di input")
    parser.add_argument("--promo", type=int, default=0, choices=[0, 1],
                        help="1 se quel giorno il prodotto è in promozione")
    args = parser.parse_args()
    try:
        r = prevedi(pd.read_csv(args.dati), args.prodotto, args.data, args.promo)
    except ValueError as errore:
        parser.exit(1, f"Errore: {errore}\n")
    print(f"Prodotto: {r['prodotto']}   Data: {r['data']}")
    print(f"Previsione modello: {r['previsione']:.1f} unità")
    print(f"La baseline (7 giorni prima): {r['baseline']:.1f} unità")
    if "intervallo_prudente" in r:
        basso, alto = r["intervallo_prudente"]
        print(f"Intervallo prudente: da {basso:.1f} a {alto:.1f} unità "
              "(errori osservati nell'ultimo anno prima della data)")
    if r["oltre_i_dati"]:
        print(f"Nota: i dati arrivano al {r['ultimo_giorno_dati']}; oltre quel "
              "giorno le previsioni alimentano lo storico, quindi l'incertezza cresce.")


if __name__ == "__main__":
    main()
