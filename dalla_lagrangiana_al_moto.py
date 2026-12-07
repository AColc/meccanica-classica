"""
# Strumento 2: dalla Lagrangiana al moto

*Meccanica Classica, capitolo 1 – Laboratorio di coding*

Il programma ripete, in tre blocchi, il metodo del capitolo; un quarto blocco anima il moto.

- **Blocco 1 – il sistema:** coordinate generalizzate, energia cinetica T, energia
  potenziale U ed eventuale funzione di dissipazione F (per l'attrito viscoso).
  È l'**unico** blocco da cambiare per studiare un altro sistema.
- **Blocco 2 – le equazioni di Lagrange:** ricavate dalla libreria sympy con le stesse
  derivate che faremmo a mano, e risolte rispetto alle accelerazioni.
- **Blocco 3 – il moto:** calcolato passo dopo passo con il metodo di Eulero-Cromer,
  e i grafici.
- **Blocco 4 – l'animazione** del moto.

Caso svolto: la perlina sull'anello che ruota (paragrafo sui vincoli mobili).

Altro caso già pronto, da attivare nel Blocco 1: il blocco sul cuneo mobile.

Librerie: numpy, sympy, matplotlib (già presenti in Google Colab).

Unità di misura: Sistema Internazionale in tutto il programma.
"""

import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

t = sp.symbols('t')   # il tempo, per i sistemi in cui T o U ne dipendono esplicitamente

# %% ==========================================================================
# BLOCCO 1 – IL SISTEMA (l'unico da cambiare)
# =============================================================================
SISTEMA = 'perlina'    # 'perlina' oppure 'cuneo'

if SISTEMA == 'perlina':
    # Coordinata generalizzata: l'angolo theta dal punto più basso dell'anello
    theta, thetadot, thetaddot = sp.symbols('theta thetadot thetaddot')
    m, g, R, omega, b = sp.symbols('m g R omega b', positive=True)
    coordinate, velocita, accelerazioni = [theta], [thetadot], [thetaddot]

    # energia cinetica, con la velocità nel sistema di riferimento del laboratorio
    T = sp.Rational(1, 2) * m * R**2 * (thetadot**2 + omega**2 * sp.sin(theta)**2)
    # energia potenziale del peso (asse z verso il basso)
    U = -m * g * R * sp.cos(theta)
    # funzione di dissipazione: attrito viscoso tra perlina e filo
    F = sp.Rational(1, 2) * b * R**2 * thetadot**2

    # Valori numerici (SI): R = 10 cm, omega = 2 omega_c, nessun attrito (b = 0)
    R_num = 0.10                                   # raggio dell'anello (m)
    g_num = 9.81                                   # accelerazione di gravità (m/s²)
    omega_c = np.sqrt(g_num / R_num)               # velocità angolare critica (rad/s)
    valori = {m: 0.010, g: g_num, R: R_num, omega: 2 * omega_c, b: 0.0}
    # m in kg, b in kg/s: nell'equazione del moto conta soltanto il rapporto b/m

elif SISTEMA == 'cuneo':
    # Coordinate generalizzate: X del cuneo, s del blocco lungo la faccia del cuneo
    X, s, Xdot, sdot, Xddot, sddot = sp.symbols('X s Xdot sdot Xddot sddot')
    m, M, g, alpha = sp.symbols('m M g alpha', positive=True)
    coordinate, velocita, accelerazioni = [X, s], [Xdot, sdot], [Xddot, sddot]

    T = (sp.Rational(1, 2) * (M + m) * Xdot**2 + m * Xdot * sdot * sp.cos(alpha)
         + sp.Rational(1, 2) * m * sdot**2)                                          # energia cinetica
    U = -m * g * s * sp.sin(alpha)                                                   # energia potenziale
    F = 0                                                                            # nessun attrito

    valori = {m: 0.50, M: 2.0, g: 9.81, alpha: np.radians(30)}   # kg, kg, m/s², rad

# %% ==========================================================================
# BLOCCO 2 – LE EQUAZIONI DI LAGRANGE
# =============================================================================
# Per ogni coordinata q: d/dt (dL/dqdot) - dL/dq + dF/dqdot = 0.
# La derivata rispetto al tempo lungo il moto si calcola con la regola della
# catena: d/dt f = somma di (df/dq) qdot + (df/dqdot) qddot, più df/dt.

L = T - U                                    # Lagrangiana
variabili = coordinate + velocita            # le variabili da cui L può dipendere
derivate = velocita + accelerazioni          # le loro derivate rispetto al tempo
equazioni = []
for q, qdot in zip(coordinate, velocita):
    p = sp.diff(L, qdot)                     # momento generalizzato
    # derivata di p lungo il moto, con la regola della catena
    dp_dt = sp.diff(p, t) + sum(sp.diff(p, x) * xdot
                                for x, xdot in zip(variabili, derivate))
    equazioni.append(dp_dt - sp.diff(L, q) + sp.diff(F, qdot))   # espressione = 0
soluzione = sp.solve(equazioni, accelerazioni)   # risolte rispetto alle accelerazioni

print("Equazioni del moto:")
for a in accelerazioni:
    sp.pprint(sp.Eq(a, soluzione[a]))
    print()

# Traduzione in una funzione numerica a(q, qdot), con i valori del Blocco 1
acc = sp.lambdify((coordinate, velocita), [soluzione[a].subs(valori) for a in accelerazioni], 'numpy')


def accelerazione(q, v):
    """Accelerazioni generalizzate (array) date le coordinate q e le velocità v."""
    return np.array(acc(q, v), dtype=float)


# %% ==========================================================================
# BLOCCO 3 – IL MOTO CON IL METODO DI EULERO-CROMER
# =============================================================================

def eulero_cromer(q0, v0, dt, durata):
    """Coordinate e velocità generalizzate a intervalli dt, da t = 0 a t = durata,
    partendo da q0 e v0. A ogni passo si aggiorna prima la velocità, con
    l'accelerazione calcolata nel punto di partenza del passo, e poi la
    posizione, con la velocità appena aggiornata."""
    n_passi = int(round(durata / dt))
    q = np.zeros((n_passi + 1, len(coordinate)))
    v = np.zeros((n_passi + 1, len(coordinate)))
    q[0], v[0] = q0, v0
    for i in range(n_passi):
        v[i + 1] = v[i] + accelerazione(q[i], v[i]) * dt   # prima la velocità...
        q[i + 1] = q[i] + v[i + 1] * dt                    # ...poi la posizione, con quella nuova
    tempi = np.linspace(0, n_passi * dt, n_passi + 1)
    return tempi, q, v


def periodo(tempi, x, centro):
    """Periodo medio (s) delle oscillazioni di x attorno al valore centro, dagli
    istanti in cui x supera centro crescendo (interpolati linearmente)."""
    scarto = x - centro
    i = np.where((scarto[:-1] < 0) & (scarto[1:] >= 0))[0]
    passaggi = tempi[i] - scarto[i] * (tempi[i + 1] - tempi[i]) / (scarto[i + 1] - scarto[i])
    return np.mean(np.diff(passaggi))


if SISTEMA == 'cuneo':
    # Controllo: le accelerazioni sono costanti; confrontiamole con l'Esempio svolto del cuneo
    a0 = accelerazione([0.0, 0.0], [0.0, 0.0])
    print(f"Accelerazione del cuneo: {a0[0]:.3f} m/s², del blocco lungo la faccia: {a0[1]:.3f} m/s²")

if SISTEMA == 'perlina':
    w = valori[omega]
    if w > omega_c:
        centro = np.arccos(omega_c**2 / w**2)      # posizione di equilibrio stabile theta_e (rad)
        Omega = w * np.sin(centro)                 # pulsazione delle piccole oscillazioni (rad/s)
    else:
        centro = 0.0                               # posizione di equilibrio stabile: punto più basso
        Omega = np.sqrt(omega_c**2 - w**2)         # pulsazione delle piccole oscillazioni (rad/s)
    print(f"Posizione di equilibrio stabile: {np.degrees(centro):.1f} gradi; "
          f"periodo delle piccole oscillazioni = {2 * np.pi / Omega:.4f} s")

    # ----- Controllo del passo: piccole oscillazioni attorno alla posizione di equilibrio
    print("\nPiccole oscillazioni (0,1 gradi): periodo numerico al variare del passo")
    for dt in (4e-3, 2e-3, 1e-3, 5e-4):
        tempi, q, v = eulero_cromer([centro + np.radians(0.1)], [0.0], dt, 3.0)
        P = periodo(tempi, q[:, 0], centro)
        print(f"  dt = {dt * 1000:.1f} ms: periodo = {P:.5f} s, "
              f"errore relativo = {P * Omega / (2 * np.pi) - 1:+.1e}")

    # ----- Fino a quale ampiezza le oscillazioni restano armoniche?
    print("\nPeriodo / periodo delle piccole oscillazioni, partendo da ferma a una distanza A")
    for A in (5, 10, 20, 30):
        tempi, q, v = eulero_cromer([centro + np.radians(A)], [0.0], 1e-4, 4.0)
        print(f"  A = {A:2d} gradi: {periodo(tempi, q[:, 0], centro) * Omega / (2 * np.pi):.3f}")

    # ----- Moti da condizioni iniziali qualsiasi
    plt.figure(figsize=(9, 4.5))
    for gradi in (85, 110, 130):
        tempi, q, v = eulero_cromer([np.radians(gradi)], [0.0], 1e-4, 1.0)
        plt.plot(tempi, np.degrees(q[:, 0]), label=f'partenza da ferma a {gradi}°')
    plt.axhline(np.degrees(centro), color='gray', ls='--', lw=1)
    plt.axhline(-np.degrees(centro), color='gray', ls='--', lw=1)
    plt.xlabel('t [s]')
    plt.ylabel('theta [gradi]')
    plt.title('La perlina sull\'anello rotante (tratteggiate: posizioni di equilibrio stabili)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.show()


# %% ==========================================================================
# BLOCCO 4 – L'ANIMAZIONE
# =============================================================================
# Per la perlina e per il cuneo il disegno è già pronto. Per un altro sistema
# bisogna scrivere un disegno apposta, sul modello di quelli qui sotto: a ogni
# fotogramma si calcolano, dalle coordinate generalizzate, le posizioni dei corpi.

from matplotlib.animation import FuncAnimation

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


if SISTEMA == 'perlina':
    # La perlina parte da ferma; provate anche 85 e 110 gradi, oppure un attrito b > 0
    theta_0 = np.radians(130)                      # posizione iniziale (rad)
    durata = 1.0                                   # durata del moto calcolato (s)
    tempi, q, v = eulero_cromer([theta_0], [0.0], 1e-4, durata)
    ogni = 50                                      # un fotogramma ogni 50 passi, cioè ogni 5 ms
    tf, th = tempi[::ogni], q[::ogni, 0]
    R_a, w = R_num, valori[omega]

    # Vista in prospettiva: asse z verticale verso l'alto, osservatore poco sopra
    # il piano orizzontale. Un punto (x, y, z) dello spazio va sullo schermo in
    # (x, z cos(e) + y sin(e)), con e angolo di elevazione dell'osservatore.
    e = np.radians(15)

    def schermo(x, y, z):
        return x, z * np.cos(e) + y * np.sin(e)

    psi = np.linspace(0, 2 * np.pi, 200)           # parametro lungo l'anello

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw={'width_ratios': [1, 1.3]})
    ax1.set_xlim(-1.4 * R_a, 1.4 * R_a)
    ax1.set_ylim(-1.4 * R_a, 1.4 * R_a)
    ax1.set_aspect('equal')
    ax1.axis('off')
    ax1.plot([0, 0], [-1.35 * R_a, 1.35 * R_a], '--', color='gray', lw=1)    # asse di rotazione
    anello, = ax1.plot([], [], color='dimgray', lw=2.5)
    scia, = ax1.plot([], [], color='orange', lw=1, alpha=0.6)
    perlina, = ax1.plot([], [], 'o', ms=13, color='orange', mec='black')
    ax1.set_title('La perlina sull\'anello (rallentatore 10 volte)')

    ax2.set_xlim(0, durata)
    limite = max(180, 1.05 * np.degrees(np.max(np.abs(th))))   # la scala segue l'angolo massimo raggiunto
    ax2.set_ylim(-limite, limite)
    ax2.set_xlabel('t [s]')
    ax2.set_ylabel('theta [gradi]')
    ax2.grid(True, linestyle='--', alpha=0.7)
    if w > omega_c:
        for segno in (1, -1):
            ax2.axhline(segno * np.degrees(np.arccos(omega_c**2 / w**2)), color='gray', ls='--', lw=1)
    curva, = ax2.plot([], [], color='orange', lw=2)
    ax2.set_title('L\'angolo theta in funzione del tempo')

    def posizione_perlina(theta, phi):
        """Coordinate (x, y, z) della perlina, in metri, con z verso l'alto."""
        return R_a * np.sin(theta) * np.cos(phi), R_a * np.sin(theta) * np.sin(phi), -R_a * np.cos(theta)

    def aggiorna(n):
        phi = w * tf[n]                            # angolo di cui ha ruotato l'anello (rad)
        # anello: circonferenza di raggio R nel piano verticale che forma l'angolo phi con l'asse x
        anello.set_data(*schermo(*posizione_perlina(psi, phi)))
        perlina.set_data(*[[c] for c in schermo(*posizione_perlina(th[n], phi))])
        inizio = max(0, n - 30)                    # scia: le posizioni degli ultimi 30 fotogrammi
        scia.set_data(*schermo(*posizione_perlina(th[inizio:n + 1], w * tf[inizio:n + 1])))
        curva.set_data(tf[:n + 1], np.degrees(th[:n + 1]))
        return anello, scia, perlina, curva

    animazione = FuncAnimation(fig, aggiorna, frames=len(tf), interval=50)   # 50 ms per 5 ms: 10 volte più lento
    mostra_animazione(fig, animazione)

elif SISTEMA == 'cuneo':
    # Il blocco parte da fermo dalla cima del cuneo; il cuneo, libero, arretra
    alfa = valori[alpha]
    base = 0.50                                    # base del cuneo (m)
    altezza = base * np.tan(alfa)                  # altezza del cuneo (m)
    lato = 0.06                                    # lato del blocco disegnato (m)
    lunghezza_faccia = base / np.cos(alfa) - lato  # strada che il blocco può percorrere (m)
    a_s = accelerazione([0.0, 0.0], [0.0, 0.0])[1]
    durata = np.sqrt(2 * lunghezza_faccia / a_s)  # istante di arrivo in fondo alla faccia (s)
    tempi, q, v = eulero_cromer([0.0, 0.0], [0.0, 0.0], 1e-4, durata)
    ogni = 50
    tf, Xf, sf = tempi[::ogni], q[::ogni, 0], q[::ogni, 1]

    fig, ax = plt.subplots(figsize=(9, 4))
    # la scala comprende il cuneo in tutte le sue posizioni; sopra resta lo spazio per la scritta
    ax.set_xlim(min(Xf.min(), 0) - 0.1, max(Xf.max(), 0) + base + 0.1)
    ax.set_ylim(-0.03, 1.2 * altezza + 0.08)
    ax.set_aspect('equal')
    ax.axhline(0, color='black', lw=1.5)           # pavimento
    cuneo, = ax.fill([], [], color='lightsteelblue', ec='black')
    blocco, = ax.fill([], [], color='orange', ec='black')
    scritta = ax.text(0.02, 0.9, '', transform=ax.transAxes)
    ax.set_title('Il blocco sul cuneo mobile (rallentatore 10 volte)')
    ax.set_xlabel('x [m]')
    # direzione della faccia (verso il basso) e direzione perpendicolare (verso l'esterno)
    lungo = np.array([np.cos(alfa), -np.sin(alfa)])
    fuori = np.array([np.sin(alfa), np.cos(alfa)])

    def aggiorna(n):
        X = Xf[n]
        cuneo.set_xy([[X, 0], [X + base, 0], [X, altezza]])
        angolo = np.array([X, altezza]) + sf[n] * lungo          # vertice del blocco sulla faccia
        vertici = [angolo, angolo + lato * lungo, angolo + lato * lungo + lato * fuori, angolo + lato * fuori]
        blocco.set_xy(vertici)
        scritta.set_text(f't = {tf[n]:.3f} s   X = {100 * X:.1f} cm   s = {100 * sf[n]:.1f} cm')
        return cuneo, blocco, scritta

    animazione = FuncAnimation(fig, aggiorna, frames=len(tf), interval=50)
    mostra_animazione(fig, animazione)

else:
    print("Per questo sistema il disegno va scritto apposta, sul modello dei due casi precedenti.")

