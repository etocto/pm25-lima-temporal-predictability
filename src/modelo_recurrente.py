"""Redes recurrentes compactas (LSTM y GRU) en PyTorch, para la tarea de pronóstico.

LSTM y GRU comparten arquitectura, optimizador, tamaño de lote y política de
detención temprana. La ÚNICA diferencia entre ambos es la celda recurrente.
Eso es deliberado: los vuelve comparables entre sí en lugar de dos modelos
sueltos con configuraciones distintas.

Se aísla en su propio módulo para que el resto del proyecto funcione aunque
PyTorch no esté instalado (los perfiles 'rapido' y 'medio' no lo requieren).
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

try:
    import torch
    import torch.nn as nn
    TORCH_OK = True

    # UN SOLO HILO, a propósito. En macOS con Anaconda, torch y sklearn cargan
    # cada uno su copia de OpenMP en el mismo proceso; si ambos usan varios
    # hilos, el entrenamiento se queda en interbloqueo — vivo, sin error y sin
    # avanzar (observado: más de diez horas parado en el primer ajuste). Con un
    # hilo, torch no toca ese pool y el problema desaparece.
    #
    # El costo es despreciable: la red es diminuta (32 unidades ocultas) y una
    # época sobre ~14 000 secuencias tarda ~0.27 s en un solo hilo, de modo que
    # un ajuste completo de 60 épocas ronda los 16 s.
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # Ya se inicializó el pool de interoperación; no es un problema.
        pass
except ImportError:                                    # pragma: no cover
    TORCH_OK = False

CELDAS = ('LSTM', 'GRU')


if TORCH_OK:
    class _RedRecurrente(nn.Module):
        def __init__(self, celda, n_estaticas, oculto, cabeza):
            super().__init__()
            Cap = nn.LSTM if celda == 'LSTM' else nn.GRU
            self.rec = Cap(1, oculto, batch_first=True)
            self.head = nn.Sequential(nn.Linear(oculto + n_estaticas, cabeza),
                                      nn.ReLU(), nn.Linear(cabeza, 1))

        def forward(self, seq, est):
            o, _ = self.rec(seq)
            return self.head(torch.cat([o[:, -1, :], est], dim=1)).squeeze(-1)


def ajustar_predecir_recurrente(celda, seq_tr, est_tr, y_tr, seq_te, est_te,
                                semilla=C.SEMILLA):
    """Entrena la celda indicada sobre la ventana de horas previas y predice.

    La partición interna de validación se toma del TRAMO TERMINAL CRONOLÓGICO
    del entrenamiento, nunca del pliegue de prueba: usar el test para la
    detención temprana introduciría una segunda fuga, distinta de la estudiada.
    """
    if not TORCH_OK:
        raise ImportError('PyTorch no está instalado; usa un perfil sin '
                          'recurrentes o instala torch (ver requirements.txt).')
    if celda not in CELDAS:
        raise ValueError(f'celda desconocida: {celda}')

    hp = C.HP
    torch.manual_seed(semilla)
    np.random.seed(semilla)

    mu_s, sd_s = seq_tr.mean(), seq_tr.std() + 1e-8
    mu_y, sd_y = y_tr.mean(), y_tr.std() + 1e-8
    mu_e, sd_e = est_tr.mean(0), est_tr.std(0) + 1e-8

    def prep(sq, es):
        return (torch.tensor(((sq - mu_s)/sd_s)[:, :, None], dtype=torch.float32),
                torch.tensor((es - mu_e)/sd_e, dtype=torch.float32))

    corte = int(len(y_tr)*0.9)
    Xs, Xe = prep(seq_tr, est_tr)
    yt = torch.tensor((y_tr - mu_y)/sd_y, dtype=torch.float32)
    i_tr, i_va = np.arange(corte), np.arange(corte, len(y_tr))

    mdl = _RedRecurrente(celda, est_tr.shape[1], hp['rec_oculto'], hp['rec_cabeza'])
    opt = torch.optim.Adam(mdl.parameters(), lr=hp['rec_lr'])
    perdida = nn.MSELoss()
    mejor, estado, malas = np.inf, None, 0

    for _ in range(hp['rec_epocas']):
        mdl.train()
        orden = np.random.permutation(i_tr)
        for i in range(0, len(orden), hp['rec_lote']):
            b = orden[i:i+hp['rec_lote']]
            opt.zero_grad()
            perdida(mdl(Xs[b], Xe[b]), yt[b]).backward()
            opt.step()
        mdl.eval()
        with torch.no_grad():
            v = (perdida(mdl(Xs[i_va], Xe[i_va]), yt[i_va]).item()
                 if len(i_va) > 10 else 0.0)
        if v < mejor - 1e-5:
            mejor = v
            estado = {k: t.clone() for k, t in mdl.state_dict().items()}
            malas = 0
        else:
            malas += 1
            if malas >= hp['rec_paciencia']:
                break

    if estado:
        mdl.load_state_dict(estado)
    mdl.eval()
    Ss, Se = prep(seq_te, est_te)
    with torch.no_grad():
        p = mdl(Ss, Se).numpy()
    return p*sd_y + mu_y
