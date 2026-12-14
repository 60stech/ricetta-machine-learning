# La ricetta per un tuo machine learning

Prevedere le unità di pasta vendute domani, prodotto per prodotto, senza saper programmare: prompt pronti, codice testabile e prova onesta contro **la baseline**.

Repo del video e della guida 60s Tech. Guida gratuita: https://60stech.it/guide

## Cos’è la baseline, in parole semplici

Esempio: lunedì scorso hai venduto 12 unità di un prodotto. **La baseline prevede 12 anche questo lunedì**: stessa quantità di 7 giorni prima, nessuna intelligenza. È il metro onesto da battere: se il modello non sbaglia meno di questa regola stupida, non serve. Nei dati veri l'errore medio è **3,23 unità al giorno per la baseline e 2,28 per il modello**. Differenza: **3,23 − 2,28 = 0,95 unità in meno a previsione**. Miglioramento: **0,95 / 3,23 = 29,4%, circa 29%**. In parole semplici: su 100 previsioni, circa **95 unità di errore in meno** in totale.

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

## Previsione per un prodotto in una data specifica

Dopo `python prepara_dati.py`, chiedi un singolo prodotto in un singolo giorno:

```bash
python predict.py --prodotto "QTY_1_1" --data 2019-01-15
```

Usa il nome esatto presente nella colonna `prodotto` di `dati.csv`. Se quel giorno è in promozione aggiungi `--promo 1`.

Output: previsione del modello, la baseline (quantità di 7 giorni prima) e intervallo prudente dagli errori dell'ultimo anno prima della data richiesta. Il modello si addestra solo con dati prima della data: niente leakage. Se la data è oltre l'ultimo giorno disponibile, lo script procede giorno per giorno usando le previsioni come storico provvisorio e avvisa che l'incertezza cresce. Se il prodotto non esiste, suggerisce i nomi simili.

Prompt per chi non programma, da incollare nella propria AI:

> Usa il repository https://github.com/60stech/ricetta-machine-learning. Voglio la previsione per il prodotto [nome esatto] nella data [AAAA-MM-GG]. Controlla prima Python, prepara ambiente virtuale e dipendenze, scarica il dataset solo dalla fonte ufficiale, esegui prepara_dati.py e i test, poi lancia predict.py con quel prodotto e quella data. Spiegami in linguaggio semplice previsione, la baseline e intervallo prudente. Se il prodotto non esiste, mostrami i nomi simili senza inventarne uno.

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

Miglioramento gradient boosting contro la baseline: **29,4%**, circa **29%**. Calcolo esplicito: **3,23 − 2,28 = 0,95** unità di errore in meno a previsione; **0,95 / 3,23 = 0,294**. Su 100 previsioni sono circa **95 unità di errore in meno** in totale. Vendita media nel test: 3,44 unità/giorno per SKU.

Caveat onesto: aggregando tutto in un'unica serie totale giornaliera, media 406 unità/giorno, il modello non batte la baseline, MAE 102,8 contro 90,5. La ricetta funziona prevedendo prodotto per prodotto, non sul totale.

Nota: `train.py` nel repo esegue il gradient boosting e il confronto con la baseline; il numero random forest è il confronto riportato in guida/video.

## Struttura

- `prepara_dati.py` — converte il CSV ufficiale in `dati.csv`
- `train.py` — feature, training, test e confronto con la baseline
- `predict.py` — previsione per un prodotto in una data specifica
- `tests/test_train.py`, `tests/test_predict.py` — test automatici, inclusa verifica anti-leakage
- `requirements.txt` — pandas, scikit-learn, pytest

## Licenze

- Dataset: vedi licenza e citazione sopra; non ridistribuito qui.
- Codice: MIT License, vedi LICENSE.

## 60s Tech

Notizie tech ogni giorno, in 60 secondi: https://60stech.it  
Guide gratuite: https://60stech.it/guide
