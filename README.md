# Meccanica Classica – i programmi dei Laboratori di coding

Questo repository raccoglie i programmi Python dei *Laboratori di coding* del libro *Meccanica Classica* di Andrea Colcelli. Ogni programma è presente in due versioni con lo stesso contenuto:

- **il notebook** (`.ipynb`), da aprire in Google Colab: si esegue nel browser senza installare nulla e mostra grafici e animazioni;
- **il programma** (`.py`), da eseguire sul proprio computer.

## Capitolo 1 – Le equazioni di Eulero-Lagrange

| Programma | Che cosa fa | Notebook |
| --- | --- | --- |
| [Strumento 1: un funzionale diventa una funzione](cap01-eulero-lagrange/funzionale_a_tratti.py) | Spezza una curva in tratti rettilinei e cerca il minimo, o il punto stazionario, del funzionale: la pista più veloce, il moto vero di una palla e di un carrello attaccato a una molla. | [![Apri in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AColc/meccanica-classica/blob/main/cap01-eulero-lagrange/funzionale_a_tratti.ipynb) |
| [Strumento 2: dalla Lagrangiana al moto](cap01-eulero-lagrange/dalla_lagrangiana_al_moto.py) | Dall'energia cinetica e dall'energia potenziale ricava le equazioni di Lagrange e calcola il moto con il metodo di Eulero-Cromer: la perlina sull'anello rotante, il blocco sul cuneo mobile. | [![Apri in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AColc/meccanica-classica/blob/main/cap01-eulero-lagrange/dalla_lagrangiana_al_moto.ipynb) |

## Come usare i notebook in Colab

1. **Aprite il notebook** con il pulsante *Open in Colab* della tabella. Per eseguirlo serve un account Google.
2. **Eseguite le celle in ordine**, dall'alto, con il pulsante ▶ a sinistra di ciascuna oppure con Maiusc+Invio. Alla prima cella Colab avvisa che il notebook non è stato creato da Google: confermate di volerlo eseguire. Le animazioni impiegano qualche secondo a comparire.
3. **Per modificare un programma** e conservare le modifiche, salvatene una copia con *File → Salva una copia in Drive*: la copia è vostra e il notebook originale resta com'è.

## Come eseguire i programmi sul proprio computer

Servono Python 3 e quattro librerie (numpy, scipy, sympy, matplotlib), che si installano con

```
pip install -r requirements.txt
```

Poi, dalla cartella del repository:

```
python cap01-eulero-lagrange/funzionale_a_tratti.py
```

I grafici e le animazioni si aprono in finestre separate: il programma prosegue quando si chiude la finestra.

I programmi sono stati provati con Python 3.11, numpy 1.26, scipy 1.13, sympy 1.14 e matplotlib 3.6.
