# Wireframe olografico nel piano di Fourier — Teoria, implementazione e stato del lavoro

> Documento di riferimento per gli script `wireframe_fourier_v1.py` … `wireframe_fourier_v4.py`.
> Riassume il problema, la soluzione analitica, la fase quadratica e la sua quantificazione
> tramite il teorema della fase stazionaria, la ridistribuzione dell'energia, e i punti aperti.

---

## Indice

1. [Il problema](#1-il-problema)
2. [Setup ottico e convenzioni](#2-setup-ottico-e-convenzioni)
3. [Soluzione analitica per un segmento (v1)](#3-soluzione-analitica-per-un-segmento-v1)
4. [Il difetto della soluzione sinc: energia concentrata](#4-il-difetto-della-soluzione-sinc-energia-concentrata)
5. [La fase quadratica lungo la linea (v2)](#5-la-fase-quadratica-lungo-la-linea-v2)
6. [Il teorema della fase stazionaria — approfondimento](#6-il-teorema-della-fase-stazionaria--approfondimento)
7. [Quantificazione della fase quadratica](#7-quantificazione-della-fase-quadratica)
8. [Forma chiusa esatta con integrali di Fresnel](#8-forma-chiusa-esatta-con-integrali-di-fresnel)
9. [Pupilla e uniformità lungo la linea (v3)](#9-pupilla-e-uniformità-lungo-la-linea-v3)
10. [Wireframe multi-linea e ridistribuzione dell'energia (v4)](#10-wireframe-multi-linea-e-ridistribuzione-dellenergia-v4)
11. [Mappa del codice](#11-mappa-del-codice)
12. [Problemi aperti e lavori futuri](#12-problemi-aperti-e-lavori-futuri)

Appendice A. [Il teorema della fase stazionaria: cosa dice, cosa significa in ottica, come lo usiamo](#appendice-a--il-teorema-della-fase-stazionaria-cosa-dice-cosa-significa-in-ottica-come-lo-usiamo)

---

## 1. Il problema

Vogliamo generare **wireframe 3D** (segmenti di retta nello spazio, e in prospettiva spline)
con un SLM phase-only posto nel **piano di Fourier** di una lente. La strategia classica per
i wireframe (es. WCSGS con punti) discretizza ogni linea in tanti spot e ottimizza
iterativamente: costoso, e la qualità dipende dal campionamento.

L'idea chiave di questa serie di script è invece:

> **Il campo che un segmento di retta produce nel piano dell'SLM ha una forma analitica
> chiusa.** Possiamo quindi scrivere direttamente il "kernel di linea" senza discretizzare,
> e usare l'ottimizzazione iterativa solo per combinare più linee tra loro.

I vantaggi attesi:

- nessuna discretizzazione della linea → niente artefatti di campionamento lungo il segmento;
- 6 gradi di libertà per linea (centro 3D + direzione 3D + lunghezza) gestiti in modo esatto,
  incluso il **tilt fuori piano** (componente assiale $c$) tramite il termine di defocus;
- costo computazionale: una singola valutazione di funzioni speciali per pixel per linea.

Il percorso ha attraversato quattro fasi, una per script:

| Script | Contributo |
|---|---|
| `wireframe_fourier_v1.py` | Soluzione analitica esatta (kernel sinc), 6 DOF |
| `wireframe_fourier_v2.py` | Fase quadratica (chirp) lungo la linea → riempimento della pupilla; forma chiusa con integrali di Fresnel; parametro `spread` |
| `wireframe_fourier_v3.py` | Studio dell'uniformità del profilo al variare dell'angolo: pupilla rettangolare vs circolare |
| `wireframe_fourier_v4.py` | Wireframe completo (cubo): loop WCSGS sulle fasi delle linee + ridistribuzione dell'energia tra le linee; z-sweep di propagazione |

---

## 2. Setup ottico e convenzioni

Configurazione **2f di Fourier**: SLM nel piano focale anteriore di una lente di focale $f$,
ricostruzione nel piano focale posteriore. In regime parassiale il campo nel piano di
ricostruzione è la trasformata di Fourier del campo sull'SLM, e uno spot **fuori fuoco**
(offset assiale $z$) si ottiene aggiungendo una fase quadratica di defocus.

Parametri fisici (comuni a tutti gli script):

- $\lambda = 532\,\mathrm{nm}$, pixel pitch $\Delta x = 8\,\mu\mathrm{m}$, risoluzione $1080\times1080$ (Holoeye PLUTO 2.1), $f = 200\,\mathrm{mm}$ (50 mm in v4).

Costanti ricorrenti nel codice:

$$
k_1 = \frac{2\pi}{\lambda f}, \qquad k_2 = \frac{\pi}{\lambda f^2}
$$

**Kernel di un punto.** Un punto in $(x_0, y_0, z_0)$ nello spazio di ricostruzione richiede
sull'SLM la fase

$$
\Phi_{\text{pt}}(x,y) = \underbrace{k_1 (x_0 x + y_0 y)}_{\text{shift trasverso (prisma)}} \;-\; \underbrace{k_2\, z_0\, r^2}_{\text{defocus (lente)}}, \qquad r^2 = x^2 + y^2 .
$$

Il campionamento del piano di ricostruzione via FFT è $\Delta x_o = \lambda f / (N_x \Delta x)$
(dimezzato con zero-padding $2\times$, usato da v3 in poi). La ricostruzione numerica di un
piano a offset $\Delta z$ si fa moltiplicando il campo SLM per
$\exp\!\left(i\,\pi \Delta z\, r^2 / \lambda f^2\right)$ prima della FFT (funzione `reconstruct`).

**Parametrizzazione della linea (6 DOF).**

$$
\mathbf{R}(t) = \mathbf{C} + t\,\mathbf{d}, \qquad t \in \left[-\tfrac{L}{2}, \tfrac{L}{2}\right]
$$

con $\mathbf{C} = (x_0, y_0, z_0)$ centro, $\mathbf{d} = (a,b,c)$ versore direzione,
$L$ lunghezza. Negli script la direzione è costruita da due angoli:

$$
a = \cos\psi\cos\theta,\quad b = \cos\psi\sin\theta,\quad c = \sin\psi
$$

dove $\theta$ è il tilt nel piano e $\psi$ il tilt fuori piano ($\psi = 0$ → segmento planare).

---

## 3. Soluzione analitica per un segmento (v1)

Il segmento è la sovrapposizione coerente (continua) dei kernel di punto lungo la curva.
Con pesatura uniforme in $t$:

$$
U_{\text{SLM}}(x,y) = \int_{-L/2}^{L/2} \exp\!\Big(i\,\Phi_{\text{pt}}\big(\mathbf{R}(t);\,x,y\big)\Big)\, dt .
$$

Il punto cruciale è che $\Phi_{\text{pt}}$ è **lineare in ciascuna coordinata del punto
target**, quindi la fase è *lineare in $t$*:

$$
\Phi_{\text{pt}}\big(\mathbf{C} + t\mathbf{d}\big) = \Phi_0(x,y) + t\, g(x,y)
$$

con

$$
\boxed{\;\Phi_0 = k_1(x_0 x + y_0 y) - k_2 z_0 r^2\;}\qquad
\boxed{\;g = k_1(a x + b y) - k_2\, c\, r^2\;}
$$

- $\Phi_0$: fase di **posizionamento del centro** della linea (prisma + defocus del centro).
- $g$: **rate di fase lungo la linea** — quanto rapidamente la fase del kernel di punto varia
  quando il punto scorre lungo il segmento. Contiene il prisma differenziale ($a, b$) e il
  defocus differenziale ($c$, tilt fuori piano). Ha le dimensioni di rad/m.

L'integrale è elementare:

$$
U_{\text{SLM}}(x,y) = e^{i\Phi_0} \int_{-L/2}^{L/2} e^{i t g}\, dt
= L\, e^{i\Phi_0}\, \mathrm{sinc}\!\left(\tfrac{L}{2}\, g\right),
\qquad \mathrm{sinc}(s) = \frac{\sin s}{s}.
$$

Questa è la formula implementata in `line_field()` di v1 (attenzione: `np.sinc` è
normalizzato, da cui l'helper `usinc(s) = np.sinc(s/np.pi)`).

**Interpretazione geometrica.** L'ampiezza $|U|$ è massima sulla curva di livello
$g(x,y) = 0$ e decade come sinc allontanandosene. Per $c = 0$ (linea planare) $g = 0$ è una
**retta** passante per l'origine dell'SLM, ortogonale alla proiezione trasversa della
direzione della linea. Per $c \neq 0$ è una **conica** (cerchio/parabola) per via del
termine $r^2$. La larghezza della frangia principale è $|g| \lesssim 2\pi/L$: più lunga è la
linea, più sottile è la struttura sull'SLM.

La ricostruzione in `encode='complex'` (campo completo, ampiezza+fase) è esatta e serve da
validazione. Il problema nasce con `encode='phase_only'`.

---

## 4. Il difetto della soluzione sinc: energia concentrata

Con un SLM phase-only illuminato uniformemente non possiamo riprodurre $|U|$: possiamo solo
scrivere $\arg U$. Ma nella soluzione sinc **quasi tutta l'ampiezza vive in una striscia
sottile** attorno a $g = 0$ (larghezza $\sim 2\pi/L$ in $g$, cioè pochi mm o meno sull'SLM
per linee di qualche mm):

- se scriviamo solo la fase, i pixel lontani dalla frangia hanno una fase "sbagliata ma
  irrilevante nel modello complesso" che però nel phase-only contribuisce con ampiezza
  piena → **rumore e artefatti**;
- l'informazione utile usa una frazione minima della pupilla → **efficienza di diffrazione
  bassissima e NA effettiva ridotta** (la linea ricostruita è più spessa del limite di
  diffrazione della pupilla piena).

Serve un modo per **distribuire l'ampiezza del kernel di linea su tutta la pupilla**,
mantenendo la stessa intensità di ricostruzione. È esattamente il ruolo della fase
quadratica.

---

## 5. La fase quadratica lungo la linea (v2)

Idea (classica nel design di diffusori e negli assioni olografici, qui applicata al kernel
di linea): siamo liberi di scegliere la **fase con cui ogni punto della linea viene
sommato**, perché l'occhio/la camera vede solo $|U_{\text{out}}|^2$. Aggiungiamo quindi un
profilo di fase lungo il parametro $t$:

$$
U_{\text{SLM}}(x,y) = e^{i\Phi_0} \int_{-L/2}^{L/2} e^{i\left[t\,g(x,y) + \varphi(t)\right]} dt,
\qquad \varphi(t) = \frac{\chi}{2}\, t^2 .
$$

$\chi$ (rad/m²) è la **curvatura del chirp**. Perché proprio quadratica? Perché è il
profilo più semplice la cui derivata è *lineare e monotona* in $t$: come vedremo con la
fase stazionaria, questo produce una **mappa biunivoca pixel ↔ punto della linea** e quindi
uno spargimento *uniforme* dell'energia. È l'analogo 1D della lente: una lente (fase
quadratica 2D) spalma un punto su tutta la pupilla; il nostro chirp (fase quadratica 1D in
$t$) spalma la frangia della linea su tutta la banda $g$.

Con il chirp la fase dell'integrando è

$$
\phi_t(t) = t\,g + \frac{\chi}{2} t^2,
$$

non più lineare in $t$: l'integrale non è più un sinc, ma resta in forma chiusa
(§8, integrali di Fresnel) ed è governato asintoticamente dal teorema della fase
stazionaria (§6).

---

## 6. Il teorema della fase stazionaria — approfondimento

### 6.1 Enunciato

Consideriamo un integrale oscillante 1D

$$
I = \int_{t_1}^{t_2} A(t)\, e^{i \phi(t)}\, dt
$$

con $A$ lentamente variabile e $\phi$ a fase "rapida" (grandi derivate). Il principio:
**dove la fase varia rapidamente, i contributi vicini oscillano e si cancellano**;
sopravvivono solo i contributi dagli intorni dei punti in cui la fase è localmente
costante, cioè i **punti stazionari** $t^*$ con

$$
\phi'(t^*) = 0 .
$$

Se $t^* \in (t_1, t_2)$ è l'unico punto stazionario e $\phi''(t^*) \neq 0$, allora

$$
\boxed{\;
I \;\approx\; A(t^*)\, \sqrt{\frac{2\pi}{|\phi''(t^*)|}}\;
\exp\!\Big( i\,\phi(t^*) + i\,\frac{\pi}{4}\,\mathrm{sgn}\,\phi''(t^*) \Big)
\;}
$$

Se invece **non esiste** alcun punto stazionario nell'intervallo, l'integrale è
$\mathcal{O}(1/\min|\phi'|)$ — piccolo, dominato dai soli contributi di bordo
(integrazione per parti).

### 6.2 Derivazione (da cima a fondo)

**Passo 1 — Cancellazione lontano dal punto stazionario.** Dove $\phi' \neq 0$ possiamo
integrare per parti:

$$
\int A e^{i\phi} dt = \int \frac{A}{i\phi'} \frac{d}{dt}\left(e^{i\phi}\right) dt
= \left[\frac{A}{i\phi'} e^{i\phi}\right]_{t_1}^{t_2} - \int \frac{d}{dt}\!\left(\frac{A}{i\phi'}\right) e^{i\phi} dt .
$$

Ogni integrazione per parti guadagna un fattore $1/\phi'$: se $|\phi'|$ è grande ovunque,
l'integrale è asintoticamente trascurabile. Quindi solo gli intorni di $\phi' = 0$
contribuiscono all'ordine dominante.

**Passo 2 — Espansione locale.** Nell'intorno di $t^*$ espandiamo in Taylor:

$$
\phi(t) \approx \phi(t^*) + \frac{1}{2}\phi''(t^*)\,(t - t^*)^2, \qquad A(t) \approx A(t^*),
$$

(il termine lineare è nullo per definizione di punto stazionario). Sostituendo, con
$u = t - t^*$:

$$
I \approx A(t^*)\, e^{i\phi(t^*)} \int_{-\infty}^{+\infty} e^{\frac{i}{2}\phi''(t^*)\, u^2} du ,
$$

dove abbiamo esteso i limiti all'infinito perché il resto dell'integrale si cancella
(Passo 1) — lecito se $t^*$ non è troppo vicino ai bordi (vedi §6.3).

**Passo 3 — Integrale di Fresnel gaussiano.** Il risultato classico
($\alpha \in \mathbb{R}$, $\alpha \neq 0$):

$$
\int_{-\infty}^{+\infty} e^{i \alpha u^2 / 2}\, du = \sqrt{\frac{2\pi}{|\alpha|}}\; e^{i \frac{\pi}{4} \mathrm{sgn}\,\alpha} .
$$

(Si dimostra ruotando il cammino di integrazione di $\pm 45°$ nel piano complesso e
riconducendosi alla gaussiana reale $\int e^{-v^2} dv = \sqrt{\pi}$.)

Combinando i tre passi si ottiene la formula del riquadro. I due ingredienti da ricordare:

- **l'ampiezza scala come $1/\sqrt{|\phi''(t^*)|}$**: più curva è la fase nel punto
  stazionario, minore è la "zona di coerenza" e minore il contributo;
- compare la **fase di Gouy discreta** $\pm\pi/4$ a seconda del segno della curvatura.

### 6.3 Validità e correzioni di bordo

- L'approssimazione richiede che la **zona di Fresnel** attorno a $t^*$, di semi-larghezza
  $\delta t \sim \sqrt{2\pi / |\phi''|}$, sia ben contenuta in $[t_1, t_2]$. Se $t^*$ esce
  dall'intervallo, l'integrale crolla; se $t^*$ è a distanza $\sim \delta t$ dal bordo, si è
  nella **zona di transizione**, descritta esattamente dagli integrali di Fresnel (per noi:
  §8 — è il motivo per cui la forma esatta ha "code" morbide ai bordi della banda invece di
  un gradino netto).
- I termini trascurati sono $\mathcal{O}(|\phi''|^{-3/2})$ ai bordi e coinvolgono $A'$,
  $\phi'''$: nel nostro caso $A \equiv 1$ e $\phi''' = 0$ (fase esattamente quadratica),
  quindi **l'unica approssimazione è il troncamento dell'intervallo** — la fase stazionaria
  è qui particolarmente accurata.

### 6.4 Applicazione al nostro integrale

Per il kernel di linea con chirp, $A = 1$ e

$$
\phi_t(t) = t\,g + \frac{\chi}{2}t^2
\;\Rightarrow\;
\phi_t'(t) = g + \chi t
\;\Rightarrow\;
\boxed{\; t^*(x,y) = -\frac{g(x,y)}{\chi} \;}, \qquad \phi_t'' = \chi \;(\text{costante}).
$$

Questa è la relazione centrale di tutto il metodo:

> **Ogni pixel $(x,y)$ dell'SLM "appartiene" a un solo punto della linea, quello di
> parametro $t^* = -g(x,y)/\chi$.** Il chirp trasforma la sovrapposizione coerente globale
> in una mappa locale pixel → punto.

Il punto stazionario cade dentro il segmento ($|t^*| \le L/2$) se e solo se

$$
|g(x,y)| \le \frac{\chi L}{2} .
$$

Applicando la formula della fase stazionaria:

$$
U_{\text{SLM}}(x,y) \;\approx\;
\begin{cases}
\sqrt{\dfrac{2\pi}{\chi}}\;
\exp\!\Big(i\,\Phi_0 - i\,\dfrac{g^2}{2\chi} + i\dfrac{\pi}{4}\Big)
& |g| < \dfrac{\chi L}{2} \quad (\text{banda attiva})\\[2ex]
\approx 0 & |g| > \dfrac{\chi L}{2}
\end{cases}
$$

dove abbiamo usato $\phi_t(t^*) = -g^2/(2\chi)$.

Osservazioni fondamentali:

1. **L'ampiezza dentro la banda è costante**: $|U| \approx \sqrt{2\pi/\chi}$, indipendente
   da $(x,y)$. Il chirp quadratico produce quindi un riempimento *piatto* — è la
   giustificazione rigorosa della scelta $\varphi(t) \propto t^2$.
2. La **fase da scrivere sull'SLM** in regime phase-only è semplicemente
   $\Phi_0 - g^2/(2\chi)$: il termine $-g^2/(2\chi)$ è una fase quadratica *in $g$*
   (non in $r$!) — per linee planari è una lente cilindrica lungo la direzione della linea,
   per linee tiltate assume la geometria conica di $g$.
3. Il **check di consistenza energetica**: l'energia del kernel sinc,
   $\int L^2\mathrm{sinc}^2(Lg/2)\,\frac{dg}{2\pi} \cdot (\text{lunghezza frangia}) = L$,
   coincide con quella del kernel chirpato, $\frac{2\pi}{\chi}\cdot\frac{\chi L}{2\pi} = L$
   per unità di misura in $g$: il chirp **redistribuisce** l'energia, non la crea né la
   distrugge — coerente con il fatto che $\varphi(t)$ non tocca $|U_{\text{out}}|$ punto per
   punto ma solo le fasi relative.

---

## 7. Quantificazione della fase quadratica

È la domanda pratica a cui la fase stazionaria risponde: **quanto chirp serve?**

Vogliamo che la banda attiva $|g| \le \chi L/2$ copra esattamente la pupilla. Detto

$$
g_{\max} = \max_{(x,y)\,\in\,\text{pupilla}} |g(x,y)|,
$$

imponiamo $\chi L / 2 = g_{\max}$, cioè

$$
\boxed{\;\chi_{\text{crit}} = \frac{2\, g_{\max}}{L}\;}
$$

- $\chi < \chi_{\text{crit}}$: la banda non copre la pupilla → parte dei pixel resta
  "spenta" (ampiezza ~0), efficienza phase-only ridotta;
- $\chi > \chi_{\text{crit}}$: tutta la pupilla è attiva ma il segmento è "sovra-spalmato":
  la mappa $t^*(g)$ comprime la linea in una porzione della banda, i bordi della linea
  ricevono zone di Fresnel tagliate e l'intensità di picco cala ($|U| \propto 1/\sqrt\chi$).

In v2 questo è parametrizzato da **`spread` ∈ [0, 1]**:

$$
\chi(\texttt{spread}) = \texttt{spread} \cdot \frac{2 g_{\max}}{L}
$$

- `spread = 0` → $\chi = 0$: si ricade esattamente nel sinc di v1 (fase piatta sulla linea);
- `spread = 1` → riempimento completo della pupilla;
- valori intermedi (0.8–0.95 usati in pratica) sono un compromesso che tiene le zone di
  transizione di Fresnel (§6.3) leggermente dentro la pupilla, riducendo il ringing ai bordi.

Nota implementativa (v3): $g_{\max}$ va calcolato **solo sui pixel dentro la pupilla
effettiva** (`gmax = np.max(np.abs(g[illum > 0]))`), altrimenti con pupilla circolare il
chirp viene sovrastimato dagli angoli dell'SLM che non vengono illuminati.

Ordini di grandezza utili: per una linea planare $g_{\max} \approx k_1 \cdot R_{\text{pup}}$
con $R_{\text{pup}}$ raggio della pupilla; per $\lambda = 532$ nm, $f = 200$ mm,
$R = 4.3$ mm, $L = 5$ mm: $g_{\max} \approx 2.5\times10^5$ rad/m e
$\chi_{\text{crit}} \approx 10^8$ rad/m² — la fase quadratica accumulata a fine segmento è
$\varphi(L/2) = \chi L^2/8 \approx 3\times10^2$ rad, cioè decine di salti di $2\pi$: ben
risolvibile dall'SLM.

---

## 8. Forma chiusa esatta con integrali di Fresnel

La fase stazionaria è l'asintotica; ma per fase esattamente quadratica l'integrale è
**esatto** in termini di integrali di Fresnel. Completando il quadrato:

$$
t g + \frac{\chi}{2}t^2 = \frac{\chi}{2}\left(t + \frac{g}{\chi}\right)^2 - \frac{g^2}{2\chi}
$$

quindi

$$
U = e^{i\Phi_0}\, e^{-i g^2/(2\chi)} \int_{-L/2}^{L/2} e^{i\frac{\chi}{2}\left(t + g/\chi\right)^2} dt .
$$

Con il cambio di variabile $s = \sqrt{\chi/\pi}\,\big(t + g/\chi\big)$ e gli integrali di
Fresnel standard $C(u) = \int_0^u \cos(\pi s^2/2)\,ds$, $S(u) = \int_0^u \sin(\pi s^2/2)\,ds$
(convenzione `scipy.special.fresnel`, che restituisce `(S, C)`):

$$
\boxed{\;
U = e^{i\Phi_0}\, e^{-i g^2/(2\chi)}\, \sqrt{\frac{\pi}{\chi}}\,
\Big[ \big(C(u_2) - C(u_1)\big) + i \big(S(u_2) - S(u_1)\big) \Big]
\;}
$$

$$
u_{1,2} = \sqrt{\frac{\chi}{\pi}} \left( \mp\frac{L}{2} + \frac{g}{\chi} \right).
$$

Proprietà:

- **Limite $\chi \to 0$**: si ritrova $U = L\, e^{i\Phi_0}\, \mathrm{sinc}(Lg/2)$ (v1);
  nel codice il caso `chi == 0` è gestito esplicitamente per evitare la divisione per zero.
- **Limite di banda profonda** ($|t^*| \ll L/2$): $C, S \to \pm 1/2$, e
  $[\cdot] \to (1 + i) = \sqrt{2}\,e^{i\pi/4}$, per cui
  $|U| \to \sqrt{\pi/\chi}\cdot\sqrt{2} = \sqrt{2\pi/\chi}$ — esattamente la predizione
  della fase stazionaria, incluso il $\pi/4$.
- Ai bordi della banda la transizione segue la **spirale di Cornu**: oscillazioni di
  ampiezza (~ ±10–20%) e roll-off morbido, non un gradino. Sono le "zone di transizione"
  di §6.3, visibili come ringing ai capi della linea ricostruita.

Questa formula è implementata identica in `line_field(chi)` (v2), `line_field(theta, illum)`
(v3) e `line_phase_fourier_spread(...)` (v4).

---

## 9. Pupilla e uniformità lungo la linea (v3)

v3 studia sperimentalmente (sweep di $\theta$ = 0°, 30°, 45°, 60°, 90°) come il **profilo
di intensità lungo la linea ricostruita** dipende dalla forma della pupilla.

### 9.1 Da dove viene il profilo: lettura inversa della fase stazionaria

La mappa $t^* = -g/\chi$ si può leggere al contrario: il punto della linea di parametro $t$
riceve contributo coerente **dalla striscia iso-$g$**

$$
\Sigma_t = \{(x,y) \in \text{pupilla} : g(x,y) = -\chi t\},
$$

di spessore in $g$ pari a una zona di Fresnel $\delta g \sim \sqrt{2\pi\chi}$. L'ampiezza
ricostruita in $t$ è proporzionale all'**estensione della striscia dentro la pupilla**
(la lunghezza della corda iso-$g$), quindi

$$
I(t) \propto \big|\ell_{\text{corda}}(t)\big|^2 .
$$

Per linee planari ($c=0$) le strisce iso-$g$ sono rette perpendicolari alla direzione
(trasversa) della linea:

- **Pupilla rettangolare** (SLM pieno): la lunghezza della corda dipende fortemente
  dall'orientazione delle frange rispetto ai lati del rettangolo. Per $\theta = 0°$ o 90° le
  corde sono costanti → linea molto uniforme; per angoli intermedi la corda varia con $t$
  (diagonali del rettangolo) → **il profilo cambia con l'angolo**. È l'osservazione empirica
  di v3: linee orizzontali ottime, ma uniformità non invariante per rotazione.
- **Pupilla circolare** di raggio $\rho$: la corda a offset perpendicolare $s$ dal centro è
  $\ell(s) = 2\sqrt{\rho^2 - s^2}$, **identica per ogni orientazione**. Il profilo è

$$
I(t) \propto \rho^2 - \left(\frac{\chi t}{k_1}\right)^2
$$

  un **profilo "semicircolare" (parabolico in intensità)**: più energia al centro, zero ai
  capi. Peggiore in uniformità assoluta, ma **perfettamente invariante per angolo** —
  i profili nei plot di v3 "collassano" l'uno sull'altro.

### 9.2 Conclusione operativa di v3

> Scegliere la **pupilla circolare** per avere un comportamento indipendente dall'angolo,
> e trattare il profilo semicircolare come una distorsione *nota e deterministica* da
> compensare (flattening). Questo è il principale punto aperto (→ §12).

Dettagli implementativi introdotti in v3: zero-padding $2\times$ prima della FFT
(campionamento più fine del piano di ricostruzione), estrazione del profilo lungo la linea
con `map_coordinates` (interpolazione bilineare sull'asse della linea), $g_{\max}$
calcolato sulla pupilla effettiva.

---

## 10. Wireframe multi-linea e ridistribuzione dell'energia (v4)

v4 assembla il tutto in un generatore di wireframe: un **cubo ruotato** (8 vertici, 12
spigoli, rotazioni XYZ intrinseche via `rotation_matrix_xyz`) reso con un loop stile
**WCSGS** (Weighted Compressive Sensing GS) in cui l'unità atomica non è più lo spot ma la
**linea intera**.

### 10.1 Struttura dell'algoritmo

Per ogni spigolo $m$ (da $\mathbf{p}_0$ a $\mathbf{p}_1$) si precalcola la **mappa di fase**
del kernel chirpato, valutata solo sui pixel dentro la pupilla:

$$
\psi_m(x,y) = \arg\Big[ e^{i\Phi_0^{(m)}}\, e^{-i g_m^2/(2\chi_m)}\, \sqrt{\tfrac{\pi}{\chi_m}}\, \mathrm{Fr}_m \Big]
$$

(`line_phase_fourier_spread`, con `spread = 0.95`). Nota: **si usa solo la fase** del
kernel, come nel WCSGS a punti — l'ampiezza del kernel è ignorata, il che è coerente
proprio perché il chirp l'ha resa quasi piatta (§6.4): l'approssimazione "fase-only del
kernel" costa poco quando `spread` ≈ 1.

Ogni linea ha un **pistone** libero $\theta_m$ (fase globale, inizializzata random). Il
loop iterativo alterna:

1. **Sovrapposizione + proiezione phase-only:**
   $\Phi_{\text{SLM}} = \arg \sum_m w_m\, e^{i(\psi_m + \theta_m)}$
2. **Stima del campo per-linea** per correlazione (l'analogo della propagazione al target):
   $$ F_m = \frac{1}{N_{\text{pix}}}\sum_{\text{pixel}} e^{i(\Phi_{\text{SLM}} - \psi_m)}, \qquad \theta_m \leftarrow \arg F_m, \quad I_m = |F_m|^2 $$
3. **Aggiornamento compressivo** (il tratto "CS" di WCSGS): a ogni iterazione si aggiorna
   solo una frazione `sub` (12%) dei pixel, scelta come finestra rotante su una permutazione
   random delle coordinate (`np.roll` su `coordslist`) — accelera molto le iterazioni con
   perdita di qualità modesta.

### 10.2 Ridistribuzione dell'energia tra le linee

Dopo il loop, le intensità per-linea $I_m$ non sono uniformi: linee con orientazioni/
lunghezze diverse "catturano" quote diverse di energia dalla pupilla condivisa (e le
interferenze mutual tra kernel non sono ortogonali). Il passo di **weighting** finale è la
correzione classica in stile GSW:

$$
w_m \;\propto\; \frac{\langle \sqrt{I}\rangle}{\sqrt{I_m}}, \qquad \sum_m w_m = 1
$$

(nel codice: `weights *= np.mean(sqrt_ints) / sqrt_ints`). Logica: il campo per-linea è
$\propto w_m$ a parità di tutto il resto, quindi per pareggiare le ampiezze $\sqrt{I_m}$ si
divide per l'ampiezza corrente. Le linee arrivate deboli vengono amplificate, le forti
attenuate → **energia uniforme tra gli spigoli del wireframe**. La sovrapposizione finale
usa questi pesi e viene proiettata phase-only.

Limiti attuali (consapevoli): `iters = 1` e un solo passo di weighting non iterato — è una
singola correzione, non un loop convergente GSW completo (→ §12).

### 10.3 Verifica volumetrica (z-sweep)

Poiché il wireframe è 3D (il cubo ruotato ha spigoli fuori piano), v4 genera uno stack di
ricostruzioni a defocus variabile $z \in [-2.5, +2.5]$ mm
(`reconstruct_intensity_defocus`, fase $-k_2 z r^2$ aggiunta prima della FFT) e lo salva
come TIFF multi-frame float32 (`propagation float.tif`, via `tifffile`). Ci si aspetta che
ogni spigolo vada a fuoco progressivamente lungo la propria estensione assiale — è la
verifica che il termine $-k_2 c\, r^2$ dentro $g$ gestisce correttamente il tilt fuori
piano.

---

## 11. Mappa del codice

| File | Funzioni chiave | Cosa verificare/riusare |
|---|---|---|
| [wireframe_fourier_v1.py](wireframe_fourier_v1.py) | `line_field()` (kernel sinc), `reconstruct(U, dz)` | Definizioni di $\Phi_0$, $g$, $k_1$, $k_2$; validazione `complex` vs `phase_only` |
| [wireframe_fourier_v2.py](wireframe_fourier_v2.py) | `spread_to_chi(spread)`, `line_field(chi)` (Fresnel) | Forma chiusa Fresnel; parametro `spread`; confronto ampiezza SLM piatta vs sinc |
| [wireframe_fourier_v3.py](wireframe_fourier_v3.py) | `line_field(theta, illum)`, `line_profile()` | Sweep angolare; pupilla rettangolare vs circolare; $g_{\max}$ ristretto alla pupilla; zero-padding |
| [wireframe_fourier_v4.py](wireframe_fourier_v4.py) | `line_phase_fourier_spread()`, `wcsgs_wireframe_fourier()`, `reconstruct_intensity_defocus()` | Loop WCSGS su linee; pesi $1/\sqrt{I_m}$; z-sweep TIFF |

Convenzioni condivise: `usinc(s) = sin(s)/s` via `np.sinc(s/np.pi)`; `scipy.special.fresnel`
restituisce `(S, C)` in quest'ordine; FFT con `fftshift(fft2(ifftshift(·), norm='ortho'))`.

Attenzione alle differenze tra script: v4 usa $f = 50$ mm (non 200), `res` quadrato, e
costruisce le griglie con `np.linspace(-1, 1, res)` invece di `(arange(N) - N/2) * dx`
(differenza di mezzo pixel e di estremi inclusi — da uniformare prima o poi).

---

## 12. Problemi aperti e lavori futuri

### 12.1 Flattening del profilo semicircolare (priorità alta)

Il profilo $I(t) \propto \rho^2 - (\chi t / k_1)^2$ della pupilla circolare è noto in forma
chiusa → è compensabile deterministicamente. Strade possibili, in ordine di eleganza:

1. **Chirp non uniforme $\varphi(t)$ generico (equidistribuzione).** La fase stazionaria dà
   la ricetta generale: con fase $\varphi(t)$ qualunque il punto stazionario soddisfa
   $g = -\varphi'(t^*)$ e la densità di energia depositata in $g$ scala come
   $1/\varphi''(t^*)$. Per ottenere un profilo target $I_\text{des}(t)$ (es. costante) con
   pupilla di corda $\ell(g)$ si impone il bilancio energetico
   $$ I_{\text{des}}(t)\,dt \;\propto\; \ell\big(\varphi'(t)\big)^2\, d(\cdot) \quad\Rightarrow\quad \text{ODE per } \varphi'(t), $$
   cioè si progetta la *velocità* con cui il parametro $t$ scorre sulla banda $g$: rallentare
   dove la corda è corta (bordi della pupilla) per depositare più energia ai capi della
   linea. È l'estensione naturale del metodo e resta analitica (o quasi: ODE 1D da
   integrare numericamente una volta sola).
2. **Riparametrizzazione dell'ampiezza della sorgente**: pesare la linea con densità
   $w(t) = 1/\ell(-\chi t)$ nell'integrale — ma con encoding phase-only l'ampiezza del
   kernel viene comunque scartata, quindi va combinata con (1).
3. **Compensazione a valle nel loop WCSGS**: pesi *interni alla singola linea* (per-segmento
   di $t$), spezzando ogni spigolo in sotto-segmenti con pesi GSW. Più bruta, ma riusa
   l'infrastruttura v4.

### 12.2 Loop WCSGS completo

- Iterare il passo di weighting (attualmente una sola correzione) fino a convergenza;
  monitorare uniformità tra linee (deviazione standard di $I_m$) ed efficienza.
- `iters > 1` con schedule di `sub`; studiare il trade-off qualità/velocità del compressive
  update.
- Le zone di sovrapposizione tra kernel di linee diverse (vertici del cubo!) producono
  interferenze: valutare pistoni ottimizzati per continuità di fase ai vertici (i vertici
  condivisi da 3 spigoli sono i punti più critici del wireframe).

### 12.3 Estensione a spline (obiettivo del repo)

Il salto concettuale è già pronto: per una curva generica $\mathbf{R}(t)$ la fase del
kernel di punto è $\Phi(t; x,y)$ non lineare in $t$, e la fase stazionaria continua a
funzionare punto per punto: $\partial_t \Phi(t^*) + \varphi'(t^*) = 0$ definisce ancora la
mappa pixel → punto curva, con ampiezza $\propto 1/\sqrt{|\partial_t^2\Phi + \varphi''|}$.
La **curvatura della curva contribuisce da sola una "fase quadratica naturale"**: per curve
abbastanza curve il chirp esplicito serve meno (collegamento con gli esperimenti
`holosplines_*` e `test_golub_curve.py`). Da derivare: la condizione di riempimento pupilla
per spline e la gestione dei punti di flesso ($\partial_t^2\Phi + \varphi'' = 0$, dove la
fase stazionaria degenera → catastrofi/caustiche, servono correzioni tipo Airy).

### 12.4 Altri punti

- **Zone di transizione di Fresnel**: apodizzare i capi della linea (super-gaussiana in $t$)
  per ridurre il ringing di Cornu ai bordi; quantificare il trade-off con la nitidezza dei
  vertici.
- **Efficienza dell'encoding phase-only**: quantificare la perdita residua
  $\eta = |\langle e^{i(\arg U)} \cdot U^* \rangle|^2 / \langle|U|^2\rangle$ in funzione di
  `spread`; eventualmente encoding tipo Davis (modulazione della profondità di fase) dove
  serve ampiezza residua.
- **Illuminazione reale non uniforme** (gaussiana): includere il profilo del laser in
  $\ell(g)$ del flattening (§12.1) — il formalismo è identico, cambia solo la funzione peso.
- **Non parassiale**: portare il kernel su geometria esatta (cfr. `non_paraxial_version.py`)
  per NA alte; $g$ smette di essere quadratica in $r$ ma la fase stazionaria resta valida.
- **Pulizia codice**: uniformare griglie e convenzioni tra v4 e v1–v3 (mezzo pixel, focale);
  fattorizzare i kernel in un modulo condiviso; test di regressione sul profilo di linea.

---

## Sintesi in una frase

Un segmento nello spazio 3D ha nel piano di Fourier un kernel analitico
$L\,e^{i\Phi_0}\mathrm{sinc}(Lg/2)$ troppo concentrato per un SLM phase-only; aggiungendo
la fase quadratica $\varphi(t) = \chi t^2/2$ con $\chi = 2g_{\max}/L$ — quantificata dal
teorema della fase stazionaria, che mappa biunivocamente ogni pixel sul punto di linea
$t^* = -g/\chi$ con ampiezza piatta $\sqrt{2\pi/\chi}$ — il kernel riempie l'intera pupilla
(forma esatta: integrali di Fresnel); la pupilla circolare rende il profilo lungo la linea
invariante per angolo (ma semicircolare, da flattenare via chirp non uniforme), e il loop
WCSGS con pesi $\propto 1/\sqrt{I_m}$ ridistribuisce uniformemente l'energia tra gli
spigoli del wireframe.

---

## Appendice A — Il teorema della fase stazionaria: cosa dice, cosa significa in ottica, come lo usiamo

Questa appendice è la versione "discorsiva" del §6: prima l'idea nuda, poi il significato
fisico in ottica, infine il dizionario preciso tra il teorema e i nostri calcoli. (La
derivazione formale passo-passo resta nel §6.2.)

### A.1 Cosa dice il teorema

Prendi un integrale di tante onde con fasi diverse:

$$
I = \int A(t)\, e^{i\phi(t)}\, dt .
$$

Ogni $t$ contribuisce con un vettorino unitario (un fasore) nel piano complesso, ruotato
dell'angolo $\phi(t)$. Sommare l'integrale significa **concatenare questi vettorini punta-coda**.

- Dove $\phi$ varia rapidamente ($|\phi'|$ grande), i fasori consecutivi ruotano in fretta:
  la catena si avvolge in cerchietti stretti e **non va da nessuna parte**. Contributo netto ≈ 0.
- Dove $\phi'(t^*) = 0$, i fasori vicini a $t^*$ puntano **quasi tutti nella stessa
  direzione**: la catena avanza in linea retta per un tratto, poi ricomincia ad avvolgersi.
  È l'unico posto in cui l'integrale "accumula".

Questo disegno è esattamente la **spirale di Cornu**: due mulinelli alle estremità collegati
da un tratto quasi rettilineo al centro — il tratto rettilineo è il punto stazionario.

Il teorema quantifica quel tratto rettilineo. Quanto è lungo? La fase resta "quasi ferma"
(entro ~1 rad) finché $\frac{1}{2}|\phi''|\,(t - t^*)^2 \lesssim \pi$, cioè su una finestra

$$
\Delta t \sim \sqrt{\frac{2\pi}{|\phi''(t^*)|}}
$$

— la **prima zona di Fresnel** in $t$. Il contributo è quindi ≈ (valore dell'integrando nel
punto) × (larghezza della zona coerente):

$$
I \approx A(t^*)\,\sqrt{\frac{2\pi}{|\phi''(t^*)|}}\;
e^{i\phi(t^*) \,\pm\, i\pi/4}.
$$

Tutto il teorema è in queste tre affermazioni:

1. **dove**: conta solo $t^*$ tale che $\phi'(t^*) = 0$;
2. **quanto**: l'ampiezza scala come $1/\sqrt{|\phi''(t^*)|}$ — curvatura di fase grande
   ⇒ zona coerente piccola ⇒ contributo piccolo;
3. **con che fase**: la fase del risultato è la fase *nel punto stazionario*, più il
   $\pm\pi/4$ ereditato dalla forma a "S" della spirale di Cornu.

E il corollario altrettanto importante: **se non c'è nessun punto stazionario
nell'intervallo, l'integrale è quasi zero** (restano solo i mulinelli di bordo).

### A.2 Cosa significa in ottica

In ottica ondulatoria ogni campo è un integrale di questo tipo: l'integrale di
diffrazione somma i contributi $e^{i k \cdot \mathrm{OPL}}$ di tutti i cammini/punti
sorgente, con $k = 2\pi/\lambda$ enorme rispetto alle scale geometriche. La fase
stazionaria è quindi **il ponte tra ottica ondulatoria e ottica geometrica**:

- **Principio di Fermat = condizione di punto stazionario.** "La luce segue il cammino di
  lunghezza ottica stazionaria" non è un postulato: è la fase stazionaria applicata
  all'integrale di diffrazione. I **raggi** dell'ottica geometrica *sono* i punti stazionari
  dell'integrale ondulatorio; tutti gli altri cammini si cancellano per interferenza.
- **Il gradiente di fase è la direzione del raggio.** Su un elemento diffrattivo con fase
  $\Phi(x,y)$, il raggio uscente dal pixel $(x,y)$ va nella direzione trasversa
  $\propto \nabla\Phi$ (nel piano di Fourier: arriva nel punto $\mathbf{x}' = \frac{\lambda f}{2\pi}\nabla\Phi$).
  È la regola pratica "la fase locale è un reticolo locale, la sua frequenza spaziale dice
  dove va la luce" — ed è di nuovo la condizione $\phi' = 0$ scritta al contrario.
- **La curvatura di fase decide la concentrazione dell'energia.** $|\phi''|$ piccolo ⇒ tanti
  punti mandano luce nello stesso posto ⇒ punto brillante (al limite $\phi'' = 0$: una
  **caustica**, dove la fase stazionaria diverge e serve la correzione di Airy — i disegni
  luminosi sul fondo di una piscina). $|\phi''|$ grande ⇒ energia spalmata. Una **lente** è
  il caso estremo controllato: fase quadratica 2D che rende stazionario *lo stesso punto
  focale* per tutti i pixel della pupilla.
- **Fase di Gouy**: il $\pm\pi/4$ per dimensione di integrazione è il salto di fase che
  un fascio accumula attraversando un fuoco ($\pi/4 + \pi/4 = \pi/2$ in 2D) — lo stesso
  termine che compare nella formula del teorema.

In sintesi: *ottica geometrica = mappa dei punti stazionari; ampiezze dell'ottica
ondulatoria = larghezze delle zone di Fresnel attorno a quei punti.*

### A.3 Come lo usiamo nei nostri calcoli

Nel nostro problema l'integrale non è su cammini ottici ma sul **parametro $t$ della
linea**: il campo SLM è la somma coerente dei kernel di punto lungo il segmento,

$$
U(x,y) = e^{i\Phi_0} \int_{-L/2}^{L/2} e^{i[\,t\,g(x,y) + \varphi(t)\,]}\, dt .
$$

Fissato un pixel $(x,y)$, il "tempo" è $t$ e la fase è $\phi_t(t) = t\,g + \varphi(t)$.
Usiamo il teorema in quattro modi distinti:

| Uso | Dove | Cosa ci dà |
|---|---|---|
| **Diagnosi** (perché il sinc è concentrato) | §4 | Senza chirp $\phi_t' = g$ mai nulla per $g \neq 0$: nessun punto stazionario ⇒ ampiezza ≈ 0 fuori dalla frangia $g = 0$. Il difetto di v1 *è* il corollario "niente punto stazionario ⇒ niente luce". |
| **Design** (quanto chirp) | §5–§7 | Con $\varphi = \chi t^2/2$: $t^* = -g/\chi$. Chiedere che $t^*$ esista per tutti i pixel della pupilla ($|g| \le \chi L/2$) dà la quantificazione $\chi = 2 g_{\max}/L$. La regola A.1-(2) con $\phi'' = \chi$ costante dice che l'ampiezza è **piatta**: $\sqrt{2\pi/\chi}$ ovunque — è il motivo per cui il chirp deve essere *quadratico* e non altro. |
| **Predizione** (profilo lungo la linea) | §9 | Lettura inversa: il punto di linea $t$ riceve luce dalla striscia iso-$g$ $g = -\chi t$; l'ampiezza è la lunghezza della corda della striscia nella pupilla ⇒ profilo semicircolare per pupilla circolare, dipendente dall'angolo per quella rettangolare. |
| **Estensione** (flattening, spline) | §12 | Con $\varphi(t)$ generico il teorema dà la mappa $g = -\varphi'(t^*)$ e la densità $1/\varphi''$: progettare $\varphi$ = progettare *dove* e *quanto densamente* ogni tratto di linea deposita energia sulla pupilla (ODE di equidistribuzione). Per curve/spline la curvatura propria della curva entra in $\phi''$ come chirp "naturale". |

Il dizionario ottico di A.2 tradotto nel nostro caso:

- il "raggio" è la coppia **pixel ↔ punto di linea**: $t^* = -g(x,y)/\chi$ dice quale punto
  del segmento è servito dal pixel $(x,y)$ (e viceversa, la striscia iso-$g$ dice quali
  pixel servono un punto);
- la "lente" è il **chirp**: fase quadratica 1D lungo $t$ che spalma la linea sulla pupilla
  esattamente come una lente spalma un punto;
- la "caustica" è il caso $\chi \to 0$: tutti i punti stazionari collassano sulla frangia
  $g = 0$ e l'ampiezza vi diverge (il sinc stretto e alto di v1 è, in questo linguaggio,
  una caustica lineare);
- la "zona di Fresnel" è la risoluzione della mappa: pixel entro
  $\delta g \sim \sqrt{2\pi\chi}$ dallo stesso iso-$g$ contribuiscono coerentemente allo
  stesso punto di linea — ed è anche la larghezza delle code di Cornu ai capi del segmento.

Un'ultima nota di fiducia nel risultato: nel nostro caso specifico $A \equiv 1$ e
$\phi''' \equiv 0$, quindi la fase stazionaria non è un'asintotica approssimata ma coincide
con la forma esatta di Fresnel (§8) ovunque tranne che nelle zone di transizione ai bordi
della banda. È il caso più pulito possibile di applicazione del teorema.
