"""Converte hierarchical_sales_data.csv nel formato lungo usato da train.py.

Input ufficiale scaricato da Mendeley Data (non incluso nel repo):
colonne DATE, QTY_<prodotto>, PROMO_<prodotto>.
Output: dati.csv con data,prodotto,quantita,promo.
"""
import pandas as pd


def converti(percorso="hierarchical_sales_data.csv", uscita="dati.csv"):
    largo = pd.read_csv(percorso)
    prodotti = [c[4:] for c in largo.columns if c.startswith("QTY_")]
    righe = []
    for prodotto in prodotti:
        parte = pd.DataFrame({
            "data": largo["DATE"],
            "prodotto": prodotto,
            "quantita": largo[f"QTY_{prodotto}"],
            "promo": largo.get(f"PROMO_{prodotto}", 0),
        })
        righe.append(parte)
    lungo = pd.concat(righe, ignore_index=True).sort_values(["prodotto", "data"])
    lungo.to_csv(uscita, index=False)
    print(f"Scritto {uscita}: {len(lungo)} righe, {len(prodotti)} prodotti")
    return lungo


if __name__ == "__main__":
    converti()
