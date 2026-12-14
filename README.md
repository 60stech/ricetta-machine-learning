# La ricetta per un tuo machine learning

Prevedere le unità di pasta vendute domani, prodotto per prodotto, senza saper programmare: prompt pronti, codice testabile e prova onesta contro **la baseline**.

Repo del video e della guida 60s Tech. Guida gratuita: https://60stech.it/guide

## Cosa fa

- Scarichi i dati reali dalla fonte ufficiale.
- Li converti in formato lungo con `prepara_dati.py`.
- Addestri un modello gradient boosting con `train.py`.
- Lo provi su un anno mai visto in training e lo confronti con la baseline: stessa quantità venduta 7 giorni prima.
- Ottieni `previsioni_test.csv` con quantità reale, previsione e baseline.

## Dati: scaricali dalla fonte, non sono nel repo

Dataset: **Hierarchical Sales Data**, vendite giornaliere di un supermercato italiano, 2014-2018, 118 serie SKU di pasta di 4 marche.

- Download ufficiale: https://data.mendeley.com/datasets/njdkntcpc9/1
- Citazione: Mancuso, Piccialli, Sudoso (2021), DOI: https://doi.org/10.17632/njdkntcpc9.1
- Licenza dataset: Mendeley dichiara CC BY-NC 3.0; UCI dichiara CC BY 4.0. Per prudenza il CSV **non è ridistribuito in questo repo**: scaricalo dalla fonte e rispetta la licenza indicata lì.

File verificato il 14/12/2026: `hierarchical_sales_data.csv`, 888.985 byte, 1.798 righe, 237 colonne (`DATE` + 118 `QTY_` + 118 `PROMO_`), dal 2014-01-02 al 2018-12-31, nessun valore mancante.

## Installazione

Serve Python 3.10 o superiore.

```bash
git clone <URL-del-repo>
cd <nome-repo>
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Esecuzione

1. Metti `hierarchical_sales_data.csv` scaricato da Mendeley nella cartella del repo.
2. Converti i dati:

```bash
python prepara_dati.py
```

3. Addestra e valuta:

```bash
python train.py
```

`train.py` legge `dati.csv` con colonne `data,prodotto,quantita,promo`, usa tutti gli anni tranne l'ultimo per il training e l'ultimo anno come test mai visto. Stampa MAE del modello e MAE della baseline e scrive `previsioni_test.csv`.

## Test

```bash
pytest -q
```

I test verificano in particolare che le medie mobili usino solo giorni passati, senza leakage dal giorno da prevedere.

## Risultati reali

Eseguiti il 14/12/2026 sul dataset ufficiale. Training 2014-2017, test 2018 mai visto, feature: giorno della settimana, mese, promo, `lag_7`, `lag_28`, `media_7`, `media_28`, tendenza, prodotto.

| Previsione per SKU, 41.890 righe test | MAE, unità/giorno |
|---|---:|
| La baseline, lag_7 | 3,23 |
| Random forest | 2,38 |
| Gradient boosting | 2,28 |

Miglioramento gradient boosting contro la baseline: **29,4%**. Vendita media nel test: 3,44 unità/giorno per SKU.

Caveat onesto: aggregando tutto in un'unica serie totale giornaliera, media 406 unità/giorno, il modello non batte la baseline, MAE 102,8 contro 90,5. La ricetta funziona prevedendo prodotto per prodotto, non sul totale.

Nota: `train.py` nel repo esegue il gradient boosting e il confronto con la baseline; il numero random forest è il confronto riportato in guida/video.

## Struttura

- `prepara_dati.py` — converte il CSV ufficiale in `dati.csv`
- `train.py` — feature, training, test e confronto con la baseline
- `tests/test_train.py` — test automatici, inclusa verifica anti-leakage
- `requirements.txt` — pandas, scikit-learn, pytest

## Licenze

- Dataset: vedi licenza e citazione sopra; non ridistribuito qui.
- Codice: da confermare dal proprietario prima della pubblicazione pubblica, consigliata MIT.

## 60s Tech

Notizie tech ogni giorno, in 60 secondi: https://60stech.it  
Guide gratuite: https://60stech.it/guide
