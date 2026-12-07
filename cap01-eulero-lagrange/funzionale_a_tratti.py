"""
# Strumento 1: un funzionale diventa una funzione

*Meccanica Classica, capitolo 1 – Laboratorio di coding*

Un calcolatore non può trattare una curva continua, che ha infiniti punti: tratta
un numero finito di valori. Spezziamo allora la curva in K tratti rettilinei. Gli
estremi sono fissati, quindi la curva è descritta dai suoi valori nei K - 1 nodi
interni e il funzionale diventa una funzione ordinaria di K - 1 variabili. La
libreria scipy ne cerca il minimo (`minimize`) oppure il punto in cui tutte le
derivate parziali si annullano (`root`).

Lo strumento è generale: per un altro funzionale basta riscrivere la funzione che
lo calcola a partire dai valori nei nodi.

- **Parte 1 – la gara delle piste:** il tempo di discesa lungo una pista a tratti.
  Animazioni: la cicloide che emerge dalla ricerca; la gara tra le piste.
- **Parte 2 – il moto vero:** l'azione a tratti di una palla e di un carrello con la molla.
  Animazione: la ricerca del minimo, prima e dopo mezzo periodo.

Librerie: numpy, scipy, matplotlib (già presenti in Google Colab).

Unità di misura: Sistema Internazionale in tutto il programma.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.optimize import minimize, root, brentq

plt.rcParams['animation.embed_limit'] = 60     # dimensione massima di un'animazione nel notebook (MB)
plt.rcParams['animation.frame_format'] = 'jpeg'  # fotogrammi compressi: animazioni più leggere


def mostra_animazione(fig, animazione):
    """Nel notebook (Google Colab, Jupyter) mostra l'animazione come filmato, con i
    comandi per fermarla e farla scorrere; eseguito da terminale, la apre in una finestra."""
    try:
        get_ipython()                  # questa funzione esiste soltanto dentro un notebook
    except NameError:
        plt.show()
        return
    from IPython.display import HTML, display
    plt.close(fig)                     # evita che compaia anche l'ultimo fotogramma come figura fissa
    display(HTML(animazione.to_jshtml()))

# %% ==========================================================================
# PARTE 1 – LA GARA DELLE PISTE
# =============================================================================
# Asse x orizzontale, asse y rivolto verso il basso, origine nel punto di
# partenza A: y è la profondità sotto A, come nel paragrafo sulla brachistocrona.

g = 9.81      # accelerazione di gravità (m/s²)
D = 2.0       # distanza orizzontale tra A e B (m)
H = 0.50      # profondità di B sotto A (m)


def tempo_di_discesa(y_interni):
    """Tempo (s) impiegato da un blocco, partito da fermo in A, lungo la pista a
    tratti che ha profondità y_interni nei nodi interni. Ogni tratto è un piccolo
    piano inclinato: il moto è uniformemente accelerato e la velocità media è la
    media delle velocità agli estremi del tratto."""
    y = np.concatenate(([0.0], y_interni, [H]))     # profondità nei nodi (m), da A a B
    lunghezze = np.sqrt(dx**2 + np.diff(y)**2)      # lunghezze dei tratti (m)
    v = np.sqrt(2 * g * y)                          # velocità nei nodi (m/s)
    return np.sum(2 * lunghezze / (v[:-1] + v[1:]))   # tempo totale (s)


# La cicloide del paragrafo sulla brachistocrona, per il confronto:
# si risolve numericamente l'equazione per theta_B e si ricava a.
theta_B = brentq(lambda th: (th - np.sin(th)) / (1 - np.cos(th)) - D / H, 0.1, 2 * np.pi - 0.1)
a = H / (1 - np.cos(theta_B))                     # raggio della ruota che genera la cicloide (m)
t_cicloide = theta_B * np.sqrt(a / g)             # tempo lungo la cicloide (s)
print(f"Cicloide: a = {a:.4f} m, profondità massima 2a = {2 * a:.4f} m, tempo = {t_cicloide:.4f} s")

dx = D                                             # con un solo tratto la pista è la rampa rettilinea
print(f"Rampa rettilinea: tempo = {tempo_di_discesa(np.array([])):.4f} s")

piste = {}
print("\n  K   tempo minimo (s)   profondità massima (m)")
for K in (2, 4, 8, 16, 32, 64):
    dx = D / K                                     # passo orizzontale tra due nodi (m)
    y_iniziali = np.linspace(0, H, K + 1)[1:-1]    # punto di partenza: la rampa rettilinea
    risultato = minimize(tempo_di_discesa, y_iniziali)
    y = np.concatenate(([0.0], risultato.x, [H]))
    piste[K] = y
    print(f"{K:3d}   {tempo_di_discesa(risultato.x):.4f}             {y.max():.4f}")

# Grafico: le piste a tratti più veloci e la cicloide
theta = np.linspace(0, theta_B, 300)
plt.figure(figsize=(9, 4.5))
plt.plot(a * (theta - np.sin(theta)), a * (1 - np.cos(theta)), color='orange', lw=3, label='cicloide')
for K in (2, 4, 8, 64):
    plt.plot(np.linspace(0, D, K + 1), piste[K], marker='o' if K < 64 else None, ms=4, label=f'{K} tratti')
plt.gca().invert_yaxis()                           # asse y verso il basso, come nel libro
plt.gca().set_aspect('equal')
plt.xlabel('x [m]')
plt.ylabel('profondità y [m]')
plt.title('Le piste a tratti più veloci da A a B')
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.show()


def riquadro_piste(profondita):
    """Limiti degli assi (m) e altezza della figura (pollici) per disegnare le piste
    da A a B: la scala si adatta a D, H e alle profondità da mostrare (m)."""
    p_min, p_max = min(0.0, np.min(profondita)), max(H, np.max(profondita))
    margine = 0.06 * max(D, p_max - p_min)
    xlim = (-margine, D + margine)
    ylim = (p_max + margine, p_min - margine)       # asse y verso il basso
    rapporto = (ylim[0] - ylim[1]) / (xlim[1] - xlim[0])
    altezza_figura = float(np.clip(6.5 * rapporto + 1.8, 3.5, 8.0))
    return xlim, ylim, altezza_figura


# %% ==========================================================================
# ANIMAZIONE 1 – LA CICLOIDE CHE EMERGE
# =============================================================================
# Ripetiamo la ricerca con 32 tratti e conserviamo la pista provata da minimize
# a ogni passo della ricerca: l'animazione mostra la rampa che si trasforma, un
# passo dopo l'altro, nella pista più veloce.

K = 32
dx = D / K
y_iniziali = np.linspace(0, H, K + 1)[1:-1]       # la ricerca parte dalla rampa rettilinea
passi_ricerca = [y_iniziali]                       # le piste provate, una per passo della ricerca
minimize(tempo_di_discesa, y_iniziali, callback=lambda yk: passi_ricerca.append(yk.copy()))
x_nodi = np.linspace(0, D, K + 1)

# la scala comprende la cicloide e tutte le piste provate durante la ricerca
xlim, ylim, altezza_figura = riquadro_piste(np.concatenate([a * (1 - np.cos(theta))] + passi_ricerca))
fig, ax = plt.subplots(figsize=(10, altezza_figura), layout='constrained')
ax.plot(a * (theta - np.sin(theta)), a * (1 - np.cos(theta)), '--', color='orange', lw=2, label='cicloide')
linea, = ax.plot([], [], 'o-', ms=3, lw=1.5, color='tab:blue', label=f'pista a {K} tratti')
ax.set_xlim(*xlim)
ax.set_ylim(*ylim)
ax.set_aspect('equal')
ax.set_xlabel('x [m]')
ax.set_ylabel('profondità y [m]')
fig.suptitle('La ricerca del minimo: dalla rampa alla pista più veloce')
ax.grid(True, linestyle='--', alpha=0.7)
ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0)   # legenda fuori dal grafico


def aggiorna(n):
    y = np.concatenate(([0.0], passi_ricerca[n], [H]))
    linea.set_data(x_nodi, y)
    ax.set_title(f'passo {n} della ricerca: tempo di discesa {tempo_di_discesa(passi_ricerca[n]):.4f} s',
                 fontsize=11)
    return linea,


animazione = FuncAnimation(fig, aggiorna, frames=len(passi_ricerca), interval=150)
mostra_animazione(fig, animazione)


# %% ==========================================================================
# ANIMAZIONE 2 – LA GARA
# =============================================================================
# Quattro blocchi partono insieme da A: lungo la rampa rettilinea, lungo le piste
# più veloci a 2 e a 8 tratti e lungo la cicloide. Su ogni tratto rettilineo il
# moto è uniformemente accelerato; lungo la cicloide l'angolo di rotolamento cresce
# uniformemente nel tempo, theta = t * radice(g/a), come nel paragrafo sulla
# brachistocrona. L'animazione è al rallentatore.

def posizione_su_pista(x_nodi, y, t):
    """Posizione (x, y) in metri, all'istante t, del blocco partito da fermo in A
    lungo la pista a tratti con nodi (x_nodi, y)."""
    lunghezze = np.sqrt(np.diff(x_nodi)**2 + np.diff(y)**2)   # lunghezze dei tratti (m)
    v = np.sqrt(2 * g * y)                                     # velocità nei nodi (m/s)
    durate = 2 * lunghezze / (v[:-1] + v[1:])                  # tempo su ciascun tratto (s)
    ingressi = np.concatenate(([0.0], np.cumsum(durate)))      # istanti di ingresso nei tratti (s)
    if t >= ingressi[-1]:
        return x_nodi[-1], y[-1]                               # il blocco è arrivato in B
    i = np.searchsorted(ingressi, t, side='right') - 1         # tratto in cui si trova il blocco
    tau_i = t - ingressi[i]                                    # tempo trascorso nel tratto (s)
    acc = g * (y[i + 1] - y[i]) / lunghezze[i]                 # accelerazione lungo il tratto (m/s²)
    s = v[i] * tau_i + 0.5 * acc * tau_i**2                    # strada percorsa nel tratto (m)
    f = s / lunghezze[i]
    return x_nodi[i] + f * (x_nodi[i + 1] - x_nodi[i]), y[i] + f * (y[i + 1] - y[i])


def posizione_su_cicloide(t):
    """Posizione (x, y) in metri, all'istante t, del blocco lungo la cicloide."""
    th = min(t * np.sqrt(g / a), theta_B)
    return a * (th - np.sin(th)), a * (1 - np.cos(th))


concorrenti = [('rampa', np.array([0.0, D]), np.array([0.0, H]), 'black'),
               ('2 tratti', np.linspace(0, D, 3), piste[2], 'tab:green'),
               ('8 tratti', np.linspace(0, D, 9), piste[8], 'tab:blue')]
arrivi = {}
for nome, xn, yn, colore in concorrenti:
    dxn = np.diff(xn)
    lunghezze = np.sqrt(dxn**2 + np.diff(yn)**2)
    v = np.sqrt(2 * g * yn)
    arrivi[nome] = np.sum(2 * lunghezze / (v[:-1] + v[1:]))
arrivi['cicloide'] = t_cicloide

# la scala comprende tutte le piste e la cicloide
xlim, ylim, altezza_figura = riquadro_piste(np.concatenate([a * (1 - np.cos(theta)), piste[2], piste[8]]))
fig, ax = plt.subplots(figsize=(10, altezza_figura), layout='constrained')
punti = {}
for nome, xn, yn, colore in concorrenti:
    ax.plot(xn, yn, '-', color=colore, lw=1.2, alpha=0.6)
    punti[nome], = ax.plot([], [], 'o', ms=11, color=colore, label=f'{nome}: arrivo dopo {arrivi[nome]:.3f} s')
ax.plot(a * (theta - np.sin(theta)), a * (1 - np.cos(theta)), '-', color='orange', lw=1.5, alpha=0.7)
punti['cicloide'], = ax.plot([], [], 'o', ms=11, color='orange', label=f'cicloide: arrivo dopo {t_cicloide:.3f} s')
ax.set_xlim(*xlim)
ax.set_ylim(*ylim)
ax.set_aspect('equal')
ax.set_xlabel('x [m]')
ax.set_ylabel('profondità y [m]')
fig.suptitle('La gara delle piste (rallentatore 5 volte)')
ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0, fontsize=9)   # legenda fuori dal grafico
# un fotogramma ogni centesimo di secondo, finché arriva anche l'ultimo blocco
istanti = np.arange(0, 1.1 * max(arrivi.values()) + 0.1, 0.01)


def aggiorna(n):
    t = istanti[n]
    for nome, xn, yn, colore in concorrenti:
        punti[nome].set_data(*[[c] for c in posizione_su_pista(xn, yn, t)])
    xc, yc = posizione_su_cicloide(t)
    punti['cicloide'].set_data([xc], [yc])
    ax.set_title(f't = {t:.2f} s', fontsize=13)    # l'orologio della gara
    return list(punti.values())


animazione = FuncAnimation(fig, aggiorna, frames=len(istanti), interval=50)   # 50 ms per 0,01 s: 5 volte più lento
mostra_animazione(fig, animazione)


# %% ==========================================================================
# PARTE 2 – IL MOTO VERO RENDE STAZIONARIA L'AZIONE
# =============================================================================
# Moto lungo una retta tra gli istanti 0 e tau, con posizioni fissate agli
# estremi. L'intervallo è diviso in K passi di durata dt: l'azione diventa una
# funzione delle K - 1 posizioni nei nodi interni.


def azione(x_interni):
    """Azione a tratti (J·s): su ogni passo la velocità è costante e l'energia
    potenziale è la media dei valori agli estremi del passo."""
    x = np.concatenate(([x_ini], x_interni, [x_fin]))   # posizioni nei nodi (m)
    v = np.diff(x) / dt                                   # velocità sui passi (m/s)
    U_media = (U(x[:-1]) + U(x[1:])) / 2                  # energia potenziale media (J)
    return np.sum(0.5 * m * v**2 - U_media) * dt          # azione (J·s)


def derivate_azione(x_interni):
    """Derivate parziali dell'azione rispetto alle posizioni nei nodi interni (J·s/m):
    a meno del fattore -dt, sono m*a - F nei nodi, con a calcolata dalle posizioni."""
    x = np.concatenate(([x_ini], x_interni, [x_fin]))
    a = (x[2:] - 2 * x[1:-1] + x[:-2]) / dt**2            # accelerazione nei nodi (m/s²)
    return -(m * a - forza(x[1:-1])) * dt                 # derivate parziali (J·s/m)


# ----- Primo caso: la palla lanciata in verticale (Esempio svolto del principio di Hamilton)
m = 0.10      # massa della palla (kg)
tau = 1.0     # durata del volo (s)
x_ini, x_fin = 0.0, 0.0   # la palla parte dalla mano e vi ritorna (m)


def U(x):
    return m * g * x                  # energia potenziale del peso, asse x verso l'alto (J)


def forza(x):
    return -m * g + 0 * x             # peso (N); "+ 0*x" restituisce un array come x


print("\nPalla lanciata: differenza massima, nei nodi, tra le posizioni trovate e la parabola esatta")
for K in (2, 4, 8, 16):
    dt = tau / K
    risultato = minimize(azione, np.zeros(K - 1), jac=derivate_azione, tol=1e-8)
    t = np.linspace(0, tau, K + 1)
    x = np.concatenate(([x_ini], risultato.x, [x_fin]))
    differenza = np.max(np.abs(x - 0.5 * g * t * (tau - t)))
    print(f"  K = {K:2d}: differenza massima = {differenza:.1e} m, azione a tratti = {risultato.fun:.4f} J·s")

# ----- Secondo caso: il carrello attaccato alla molla (paragrafo sui limiti del modello)
m = 0.50      # massa del carrello (kg)
k = 20.0      # costante elastica della molla (N/m)
w0 = np.sqrt(k / m)                   # pulsazione dell'oscillatore (rad/s)
print(f"\nCarrello: mezzo periodo = {np.pi / w0:.3f} s")
x_ini, x_fin = 0.0, 0.05              # posizioni agli istanti 0 e tau (m)


def U(x):
    return 0.5 * k * x**2             # energia potenziale della molla (J)


def forza(x):
    return -k * x                     # forza della molla (N)


def moto_esatto(t):
    """Soluzione esatta dell'equazione dell'oscillatore con gli estremi fissati (m)."""
    return x_fin * np.sin(w0 * t) / np.sin(w0 * tau)


# Intervallo più breve di mezzo periodo: il moto vero è un minimo dell'azione
tau = 0.25
print(f"tau = {tau} s: differenza massima, nei nodi, tra il minimo trovato e il moto vero")
differenze = {}
for K in (5, 10, 20, 40, 80, 160):
    dt = tau / K
    x_iniziali = np.linspace(x_ini, x_fin, K + 1)[1:-1]   # punto di partenza: moto uniforme
    risultato = minimize(azione, x_iniziali, jac=derivate_azione, tol=1e-8)
    t = np.linspace(0, tau, K + 1)
    x = np.concatenate(([x_ini], risultato.x, [x_fin]))
    differenze[K] = np.max(np.abs(x - moto_esatto(t)))
    print(f"  K = {K:3d}: differenza massima = {differenze[K]:.2e} m")

# Intervallo più lungo di mezzo periodo: il minimo non c'è, il punto stazionario sì
tau = 0.75
K = 40
dt = tau / K
x_iniziali = np.linspace(x_ini, x_fin, K + 1)[1:-1]
risultato = minimize(azione, x_iniziali, jac=derivate_azione, tol=1e-8)
print(f"\ntau = {tau} s, K = {K}, ricerca del minimo:")
print(f"  riuscita: {risultato.success} ({risultato.message})")
print(f"  posizione più lontana trovata: {np.max(np.abs(risultato.x)):.0f} m, azione: {risultato.fun:.2e} J·s")

stazionario = root(derivate_azione, x_iniziali)
t = np.linspace(0, tau, K + 1)
x = np.concatenate(([x_ini], stazionario.x, [x_fin]))
print("Ricerca del punto stazionario (derivate parziali nulle):")
print(f"  riuscita: {stazionario.success}, differenza massima dal moto vero: "
      f"{np.max(np.abs(x - moto_esatto(t))):.1e} m")

# Grafici: il punto stazionario a confronto con il moto vero; come diminuisce, al
# crescere di K, la differenza massima tra le posizioni trovate e il moto vero
t_fine = np.linspace(0, tau, 400)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
ax1.plot(t_fine, 100 * moto_esatto(t_fine), color='orange', lw=3, label='moto vero')
ax1.plot(t, 100 * x, 'o', ms=4, color='black', label=f'punto stazionario, K = {K}')
ax1.set_xlabel('t [s]')
ax1.set_ylabel('x [cm]')
ax1.set_title(f'Carrello, tau = {tau} s')
ax1.grid(True, linestyle='--', alpha=0.7)
ax1.legend()
Ks = np.array(list(differenze.keys()))
ax2.loglog(Ks, list(differenze.values()), 'o-', label='tau = 0.25 s: minimo dell\'azione')
ax2.loglog(Ks, differenze[5] * (5 / Ks)**2, '--', color='gray', label='proporzionale a 1/K²')
ax2.set_xlabel('numero di passi K')
ax2.set_ylabel('differenza massima dal moto vero [m]')
ax2.set_title('Carrello: posizioni trovate e moto vero')
ax2.grid(True, which='both', linestyle='--', alpha=0.5)
ax2.legend()
plt.tight_layout()
plt.show()


# %% ==========================================================================
# ANIMAZIONE 3 – IL MINIMO CHE NON C'È
# =============================================================================
# Seguiamo minimize passo dopo passo, con K = 40, prima e dopo mezzo periodo.
# Con tau = 0,25 s il moto provato si avvicina al moto vero; con tau = 0,75 s
# si allontana sempre di più e l'azione diminuisce senza fermarsi. Nel secondo
# pannello la scala verticale cambia a ogni fotogramma: guardate i numeri sull'asse.

K = 40
casi = {}
for tau in (0.25, 0.75):
    dt = tau / K
    x_iniziali = np.linspace(x_ini, x_fin, K + 1)[1:-1]
    passi_ricerca = [x_iniziali]
    minimize(azione, x_iniziali, jac=derivate_azione, tol=1e-8,
             callback=lambda xk: passi_ricerca.append(xk.copy()))
    azioni = [azione(xk) for xk in passi_ricerca]
    t_fine = np.linspace(0, tau, 400)
    casi[tau] = (np.linspace(0, tau, K + 1), passi_ricerca, azioni, t_fine, moto_esatto(t_fine))

fig, assi = plt.subplots(1, 2, figsize=(11, 4.5))
linee, scritte = {}, {}
for ax, tau in zip(assi, casi):
    t_nodi, passi_ricerca, azioni, t_fine, esatto = casi[tau]
    ax.plot(t_fine, 100 * esatto, color='orange', lw=3, label='moto vero')
    linee[tau], = ax.plot([], [], 'o-', ms=3, color='black', label='moto provato da minimize')
    scritte[tau] = ax.text(0.03, 0.04, '', transform=ax.transAxes, fontsize=10)
    ax.set_xlim(0, tau)
    ax.set_xlabel('t [s]')
    ax.set_ylabel('x [cm]')
    ax.set_title(f'tau = {tau} s ' + ('(meno di mezzo periodo)' if tau < np.pi / w0 else '(più di mezzo periodo)'))
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend(loc='upper left', fontsize=9)
n_fotogrammi = max(len(c[1]) for c in casi.values()) + 5    # gli ultimi fotogrammi restano fermi


def aggiorna(n):
    for ax, tau in zip(assi, casi):
        t_nodi, passi_ricerca, azioni, t_fine, esatto = casi[tau]
        j = min(n, len(passi_ricerca) - 1)
        x = 100 * np.concatenate(([x_ini], passi_ricerca[j], [x_fin]))   # posizioni in cm
        linee[tau].set_data(t_nodi, x)
        ampiezza = max(np.max(np.abs(x)), np.max(np.abs(100 * esatto)))
        ax.set_ylim(-1.3 * ampiezza, 1.3 * ampiezza)
        scritte[tau].set_text(f'passo {j}: azione = {azioni[j]:.3e} J·s')
    return list(linee.values()) + list(scritte.values())


animazione = FuncAnimation(fig, aggiorna, frames=n_fotogrammi, interval=400)
mostra_animazione(fig, animazione)
