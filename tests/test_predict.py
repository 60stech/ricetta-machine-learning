import pandas as pd
import pytest

from predict import prevedi


def dati_finti():
    # Solo test: due prodotti, quantità regolari, nessun dato reale.
    date = pd.date_range("2016-01-01", periods=800, freq="D")
    righe = []
    for prodotto, base in [("pasta", 10), ("riso", 5)]:
        for i, data in enumerate(date):
            righe.append({"data": data, "prodotto": prodotto,
                          "quantita": base + (i % 7), "promo": 0})
    return pd.DataFrame(righe)


def test_previsione_prodotto_data_nel_passato():
    r = prevedi(dati_finti(), "pasta", "2018-01-15")
    assert r["prodotto"] == "pasta" and r["data"] == "2018-01-15"
    assert r["previsione"] >= 0 and r["baseline"] >= 0
    assert r["oltre_i_dati"] is False
    basso, alto = r["intervallo_prudente"]
    assert 0 <= basso <= alto


def test_previsione_oltre_ultimo_giorno():
    df = dati_finti()
    ultimo = df["data"].max()
    r = prevedi(df, "riso", (ultimo + pd.Timedelta(days=10)).date().isoformat())
    assert r["oltre_i_dati"] is True
    assert r["previsione"] >= 0


def test_prodotto_inesistente():
    with pytest.raises(ValueError, match="non trovato"):
        prevedi(dati_finti(), "past", "2018-01-15")


def test_data_troppo_presto():
    with pytest.raises(ValueError, match="troppo presto"):
        prevedi(dati_finti(), "pasta", "2016-01-10")
