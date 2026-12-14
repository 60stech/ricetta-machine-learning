"""Prevede le vendite di domani. Input: dati.csv (data,prodotto,quantita,promo).
Training: tutti gli anni tranne l'ultimo. Test: ultimo anno, mai visto.
Baseline: stessa quantita di 7 giorni prima. Vince chi ha MAE piu' basso.
"""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

FEATURES = ["giorno_settimana", "mese", "promo", "lag_7", "lag_28",
            "media_7", "media_28", "tendenza", "prodotto_id"]


def prepara(df):
    df = df.copy()
    df["data"] = pd.to_datetime(df["data"])
    if "promo" not in df:
        df["promo"] = 0
    df = df.sort_values(["prodotto", "data"])
    df["prodotto_id"] = df["prodotto"].astype("category").cat.codes
    df["giorno_settimana"] = df["data"].dt.dayofweek
    df["mese"] = df["data"].dt.month
    g = df.groupby("prodotto")["quantita"]
    df["lag_7"] = g.shift(7)      # vendita di una settimana fa
    df["lag_28"] = g.shift(28)    # vendita di quattro settimane fa
    # shift(1): la media usa solo giorni gia' passati, mai oggi (niente leakage)
    df["media_7"] = g.transform(lambda s: s.shift(1).rolling(7).mean())
    df["media_28"] = g.transform(lambda s: s.shift(1).rolling(28).mean())
    df["tendenza"] = df["media_7"] - df["media_28"]
    return df.dropna().reset_index(drop=True)


def main(percorso="dati.csv"):
    df = prepara(pd.read_csv(percorso))
    anno_test = df["data"].dt.year.max()
    train = df[df["data"].dt.year < anno_test]
    test = df[df["data"].dt.year == anno_test]
    if train.empty or test.empty:
        raise ValueError("Servono almeno due anni di dati: training + test.")
    modello = HistGradientBoostingRegressor(random_state=42)
    modello.fit(train[FEATURES], train["quantita"])
    previsione = modello.predict(test[FEATURES]).clip(min=0)
    mae_modello = mean_absolute_error(test["quantita"], previsione)
    mae_baseline = mean_absolute_error(test["quantita"], test["lag_7"])
    print(f"Anno di test: {anno_test}  righe test: {len(test)}")
    print(f"MAE modello : {mae_modello:.2f} unita' al giorno")
    print(f"MAE baseline: {mae_baseline:.2f} unita' al giorno")
    print("Il modello batte la baseline." if mae_modello < mae_baseline
          else "La baseline vince: il modello non basta, dillo e migliora i dati.")
    out = test[["data", "prodotto", "quantita"]].copy()
    out["previsione"] = previsione.round(1)
    out["baseline"] = test["lag_7"]
    out.to_csv("previsioni_test.csv", index=False)
    return mae_modello, mae_baseline


if __name__ == "__main__":
    main()
