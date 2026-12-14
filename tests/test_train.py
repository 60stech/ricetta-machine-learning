import pandas as pd
from train import prepara


def dati_finti():
    # Solo per i test automatici: NON sono dati reali ne' risultati.
    date = pd.date_range("2017-01-01", periods=400, freq="D")
    return pd.DataFrame({"data": date, "prodotto": "pasta",
                         "quantita": range(400), "promo": 0})


def test_niente_leakage():
    df = prepara(dati_finti())
    riga = df.iloc[0]
    # media_7 deve essere la media dei 7 giorni PRIMA, senza oggi
    atteso = riga["quantita"] - 4  # serie 0,1,2,...: media di -7..-1
    assert abs(riga["media_7"] - atteso) < 1e-9
    assert riga["lag_7"] == riga["quantita"] - 7


def test_colonne():
    df = prepara(dati_finti())
    for col in ["lag_7", "lag_28", "media_7", "media_28", "tendenza"]:
        assert col in df and df[col].notna().all()
