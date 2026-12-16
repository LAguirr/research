import copy
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import time


# 1. Configuración reproducible y datos anisotrópicos (sin escalar)
torch.manual_seed(42)
np.random.seed(42)

iris = load_iris()
X_train, X_val, y_train, y_val = train_test_split(
    iris.data,
    iris.target,
    test_size=0.3,
    random_state=42,
    stratify=iris.target,
)

train_ds = TensorDataset(
    torch.tensor(X_train, dtype=torch.float32),
    torch.tensor(y_train, dtype=torch.long),
)
X_val_t = torch.tensor(X_val, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.long)


# 2. Modelo clásico suave (MLP C^inf)
class SmoothMLP(nn.Module):

  def __init__(self):
    super().__init__()
    self.net = nn.Sequential(
        nn.Linear(4, 32),
        nn.Tanh(),
        nn.Linear(32, 32),
        nn.Tanh(),
        nn.Linear(32, 3),
    )

  def forward(self, x):
    return self.net(x)


base_model = SmoothMLP()
hybrid_model = copy.deepcopy(base_model)
criterion = nn.CrossEntropyLoss()


# 3. Optimizador Híbrido: Precondicionamiento Fisher + SAM + Polyak Acotado + EMA
class GeometricPolyakSAM:

  def __init__(
      self,
      model,
      rho=0.05,
      beta2=0.95,
      c=15.0,
      eta_max=0.25,
      ema_decay=0.92,
      l_star=0.0,
  ):
    self.model = model
    self.rho = rho  # Radio de vecindario plano (SAM)
    self.beta2 = beta2  # Memoria de curvatura diagonal
    self.c = c  # Factor de decaimiento exponencial: alpha = -ln(1 - 1/c)
    self.eta_max = eta_max  # Cota superior de seguridad para el paso
    self.ema_decay = ema_decay
    self.l_star = l_star
    self.step_count = 0

    self.params = [p for p in model.parameters() if p.requires_grad]
    self.v = [torch.zeros_like(p) for p in self.params]
    self.ema_params = [p.detach().clone() for p in self.params]

  def step(self, x, y, loss_fn):
    self.step_count += 1

    # --- Fase A: Gradiente nominal y perturbación hacia el peor caso (SAM) ---
    self.model.zero_grad()
    loss_nominal = loss_fn(self.model(x), y)
    loss_nominal.backward()

    with torch.no_grad():
      grad_norm = torch.sqrt(
          sum(p.grad.pow(2).sum() for p in self.params if p.grad is not None)
      )
      scale = self.rho / (grad_norm + 1e-12)
      epsilons = []
      for p in self.params:
        e = p.grad * scale
        epsilons.append(e)
        p.add_(e)  # Desplazamiento temporal a theta + epsilon

    # --- Fase B: Gradiente en punto perturbado y cálculo de Polyak Precondicionado ---
    self.model.zero_grad()
    loss_perturbed = loss_fn(self.model(x), y)
    loss_perturbed.backward()

    with torch.no_grad():
      # Restaurar pesos originales antes de aplicar el paso
      for p, e in zip(self.params, epsilons):
        p.sub_(e)

      directions = []
      precond_inner_prod = 0.0
      bias_correction = 1.0 - (self.beta2**self.step_count)

      for i, p in enumerate(self.params):
        g_tilde = p.grad
        # Actualizar estimador diagonal de curvatura (Fisher empírica)
        self.v[i].mul_(self.beta2).addcmul_(
            g_tilde, g_tilde, value=1.0 - self.beta2
        )
        v_hat = self.v[i] / bias_correction

        # Dirección precondicionada d_t = P_t^{-1} * g_tilde
        d_t = g_tilde / (torch.sqrt(v_hat) + 1e-8)
        directions.append(d_t)

        # Producto interno <g_tilde, P_t^{-1} g_tilde>
        precond_inner_prod += torch.sum(g_tilde * d_t).item()

      # Paso de Polyak acotado
      gap = max(0.0, loss_perturbed.item() - self.l_star)
      eta_t = min(self.eta_max, gap / (self.c * precond_inner_prod + 1e-6))

      # Actualización de pesos y Promedio Móvil Exponencial (EMA)
      for i, (p, d_t) in enumerate(zip(self.params, directions)):
        p.sub_(d_t, alpha=eta_t)
        self.ema_params[i].mul_(self.ema_decay).add_(
            p, alpha=1.0 - self.ema_decay
        )

    return loss_nominal.item()

  def eval_with_ema(self, x, y, loss_fn):
    backups = [p.detach().clone() for p in self.params]
    with torch.no_grad():
      for p, ema_p in zip(self.params, self.ema_params):
        p.copy_(ema_p)
      logits = self.model(x)
      loss = loss_fn(logits, y).item()
      acc = (logits.argmax(dim=1) == y).float().mean().item()
      for p, b in zip(self.params, backups):
        p.copy_(b)
    return loss, acc


# 4. Bucle de entrenamiento comparativo (100 epochs)
EPOCHS = 80
BATCH_SIZE = 16
sgd_opt = torch.optim.SGD(base_model.parameters(), lr=0.003, momentum=0.9)
hybrid_opt = GeometricPolyakSAM(
    hybrid_model, rho=0.04, beta2=0.95, c=18.0, eta_max=0.2, ema_decay=0.90
)

hist = {
    'base_train': [],
    'base_val': [],
    'base_acc': [],
    'hyb_train': [],
    'hyb_val': [],
    'hyb_acc': [],
}
t0 = time.time()
loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

for epoch in range(EPOCHS):
  # Entrenamiento Híbrido (con mismo orden de batches)
  h_loss_ep = 0.0
  for bx, by in loader:
    step_loss = hybrid_opt.step(bx, by, criterion)
    h_loss_ep += step_loss * len(bx)
  hist['hyb_train'].append(h_loss_ep / len(train_ds))

  h_val_loss, h_val_acc = hybrid_opt.eval_with_ema(X_val_t, y_val_t, criterion)
  hist['hyb_val'].append(h_val_loss)
  hist['hyb_acc'].append(h_val_acc)
  hist['hyb_time_sec'] = time.time() - t0
t0 = time.time()
for epoch in range(EPOCHS):
  # Entrenamiento Baseline
  b_loss_ep = 0.0
  for bx, by in loader:
    sgd_opt.zero_grad()
    loss = criterion(base_model(bx), by)
    loss.backward()
    sgd_opt.step()
    b_loss_ep += loss.item() * len(bx)
  hist['base_train'].append(b_loss_ep / len(train_ds))

  with torch.no_grad():
    val_logits = base_model(X_val_t)
    hist['base_val'].append(criterion(val_logits, y_val_t).item())
    hist['base_acc'].append(
        (val_logits.argmax(dim=1) == y_val_t).float().mean().item()
    )
    hist['base_time_sec'] = time.time() - t0



# 5. Cálculo de métricas de falsabilidad científica
def log_linearity_r2(losses):
  t = np.arange(len(losses))
  log_l = np.log(np.array(losses) + 1e-8)
  corr = np.corrcoef(t, log_l)[0, 1]
  return corr**2


def total_variation(losses):
  return np.sum(np.abs(np.diff(losses)))



print('=== COMPARACIÓN CUANTITATIVA ('+str(EPOCHS)+' EPOCHS) ===')
print(
    f'Baseline (SGD+Mom) -> Train Loss: {hist["base_train"][-1]:.5f} | Val Loss:'
    f' {hist["base_val"][-1]:.5f} | Acc: {hist["base_acc"][-1]*100:.1f}%'
    f' | Tiempo: {hist["base_time_sec"]:.2f}s'
)
print(
    f'   Linealidad Exponencial (R²_log): {log_linearity_r2(hist["base_train"]):.4f}'
    f' | Volatilidad Val (TV): {total_variation(hist["base_val"]):.4f}'

)
print(
    f'Híbrido (SAM+Polyak) -> Train Loss: {hist["hyb_train"][-1]:.5f} | Val'
    f' Loss: {hist["hyb_val"][-1]:.5f} | Acc: {hist["hyb_acc"][-1]*100:.1f}%'
    f' | Tiempo: {hist["hyb_time_sec"]:.2f}s'
)
print(
    f'   Linealidad Exponencial (R²_log): {log_linearity_r2(hist["hyb_train"]):.4f}'
    f' | Volatilidad Val (TV): {total_variation(hist["hyb_val"]):.4f}'
)

# 6. Visualización en escala lineal y logarítmica
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
epochs_arr = np.arange(1, EPOCHS + 1)

# Panel izquierdo: Escala Lineal (comparación directa con Fig 1.4)
axes[0].plot(
    epochs_arr,
    hist['base_train'],
    'b--',
    alpha=0.6,
    label='Baseline Train (SGD)',
)
axes[0].plot(
    epochs_arr, hist['base_val'], 'orange', alpha=0.6, label='Baseline Val (SGD)'
)
axes[0].plot(
    epochs_arr,
    hist['hyb_train'],
    'b-',
    linewidth=2,
    label='Híbrido Train (Polyak-SAM)',
)
axes[0].plot(
    epochs_arr,
    hist['hyb_val'],
    'darkorange',
    linewidth=2,
    label='Híbrido Val (EMA)',
)
axes[0].set_title('Convergencia en Escala Lineal')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Cross-Entropy Loss')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Panel derecho: Escala Logarítmica (una exponencial pura aparece como línea recta)
axes[1].semilogy(
    epochs_arr, hist['base_train'], 'b--', alpha=0.6, label='Baseline Train'
)
axes[1].semilogy(
    epochs_arr,
    hist['hyb_train'],
    'b-',
    linewidth=2,
    label='Híbrido Train (Recta = Exp. Pura)',
)
axes[1].semilogy(
    epochs_arr, hist['hyb_val'], 'darkorange', linewidth=2, label='Híbrido Val'
)
axes[1].set_title('Prueba de Decaimiento Exponencial (Escala Log)')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('log(Loss)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()