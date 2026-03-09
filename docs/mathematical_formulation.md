# GenoPINN — Formulación Matemática

> **D_eff como Red Neuronal Dual: Estructura Química + Expresión Transcriptómica**

---

## 1. Problema Base: Difusión Pasiva en PAMPA

La Segunda Ley de Fick describe el transporte de masa por difusión:

$$\frac{\partial C(x, t)}{\partial t} = D_{eff} \cdot \frac{\partial^2 C(x, t)}{\partial x^2}$$

Donde:
- $C(x, t)$ = concentración del fármaco en la posición $x$ y tiempo $t$
- $D_{eff}$ = coeficiente de difusión efectivo (cm²/s)
- $x \in [0, L]$ = posición dentro de la membrana ($L$ = espesor, ~125 μm)

**Limitación clásica:** $D_{eff}$ es una constante escalar que sólo captura difusión pasiva.

---

## 2. Innovación GenoPINN: $D_{eff}$ como Función Aprendida

Reemplazamos la constante $D_{eff}$ por una función parametrizada:

$$\boxed{D_{eff}(\mathbf{m}, \boldsymbol{\phi}) = D_{PAMPA} \cdot \text{softplus}\!\left(\mathcal{N}_\theta(\mathbf{m}, \boldsymbol{\phi})\right)}$$

| Símbolo | Descripción | Dimensión |
|---|---|---|
| $D_{PAMPA}$ | Coeficiente de difusión pasiva medido en PAMPA | escalar ($\mathbb{R}^+$) |
| $\mathbf{m}$ | Vector de descriptores moleculares (ECFP4 + MACCS + fisicoquímicos) | $\mathbb{R}^{2220}$ |
| $\boldsymbol{\phi}$ | Vector de expresión ADME del scRNA-seq | $\mathbb{R}^{46}$ |
| $\mathcal{N}_\theta$ | Red neuronal dual-encoder con parámetros $\theta$ | $\mathbb{R}^{2266} \to \mathbb{R}$ |
| $\text{softplus}(z)$ | $= \ln(1 + e^z)$, garantiza $D_{eff} > 0$ | $\mathbb{R} \to \mathbb{R}^+$ |

---

## 3. Arquitectura de $\mathcal{N}_\theta$ (Dual-Encoder)

```
┌─────────────────────────────────────────────────────────────────┐
│                        D_eff Network                           │
│                                                                 │
│  ┌──────────────────────┐    ┌──────────────────────┐          │
│  │   Chemical Encoder    │    │   Genomic Encoder     │          │
│  │                        │    │                        │          │
│  │  m ∈ ℝ^{2220}         │    │  φ ∈ ℝ^{46}           │          │
│  │       │                │    │       │                │          │
│  │  FC(2220→256) + BN     │    │  FC(46→128) + BN      │          │
│  │  + ReLU + Dropout(0.1) │    │  + ReLU + Dropout(0.1)│          │
│  │       │                │    │       │                │          │
│  │  FC(256→128) + BN      │    │  FC(128→128) + BN     │          │
│  │  + ReLU + Dropout(0.1) │    │  + ReLU + Dropout(0.1)│          │
│  │       │                │    │       │                │          │
│  │  h_chem ∈ ℝ^{128}     │    │  h_gene ∈ ℝ^{128}    │          │
│  └───────┬────────────────┘    └───────┬────────────────┘          │
│          │                              │                          │
│          └──────────┬───────────────────┘                          │
│                     │ Concatenación                                │
│              [h_chem ⊕ h_gene] ∈ ℝ^{256}                         │
│                     │                                              │
│             FC(256→128) + ReLU + Dropout                           │
│                     │                                              │
│             FC(128→64) + ReLU + Dropout                            │
│                     │                                              │
│               FC(64→1) → raw scalar                                │
│                     │                                              │
│              softplus(·) → factor > 0                              │
│                     │                                              │
│           × D_PAMPA → D_eff                                        │
└─────────────────────────────────────────────────────────────────┘
```

---

## 4. Función de Pérdida Compuesta

$$\mathcal{L}_{total} = \underbrace{\mathcal{L}_{data}}_{\text{Fidelidad a datos}} + \lambda_1 \underbrace{\mathcal{L}_{physics}}_{\text{Restricción de Fick}} + \lambda_2 \underbrace{\mathcal{L}_{reg}}_{\text{Regularización}}$$

### 4.1 Término de Datos ($\mathcal{L}_{data}$)

$$\mathcal{L}_{data} = \frac{1}{N} \sum_{i=1}^{N} \left( \log_{10} D_{eff,i}^{pred} - \log_{10} P_{eff,i}^{exp} \right)^2$$

### 4.2 Término de Física ($\mathcal{L}_{physics}$) — Residual de Fick

$$\mathcal{L}_{physics} = \frac{1}{M} \sum_{j=1}^{M} \left( \frac{\partial \hat{C}_j}{\partial t} - D_{eff}(\mathbf{m}_j, \boldsymbol{\phi}_j) \cdot \frac{\partial^2 \hat{C}_j}{\partial x^2} \right)^2$$

- $\hat{C}(x,t)$ = concentración predicha por la red auxiliar `ConcentrationNetwork`
- $\{(x_j, t_j)\}_{j=1}^M$ = puntos de colocación muestreados por Latin Hypercube
- Las derivadas parciales se calculan por **autodiff de PyTorch**

### 4.3 Término de Regularización ($\mathcal{L}_{reg}$)

$$\mathcal{L}_{reg} = \lambda_3 \underbrace{\left\| \frac{\partial D_{eff}}{\partial \boldsymbol{\phi}} \right\|_1}_{\text{Esparsidad genómica}} + \underbrace{\|\theta\|_2^2}_{\text{Weight decay}}$$

La esparsidad L1 sobre $\partial D_{eff}/\partial \boldsymbol{\phi}$ asegura que solo los genes ADME biológicamente relevantes influyan significativamente en $D_{eff}$.

---

## 5. Condiciones de Frontera

| Frontera | Condición | Interpretación |
|---|---|---|
| Donante ($x = 0$) | $C(0, t) = C_0 \cdot e^{-k_d t}$ | Decaimiento exponencial del compartimento donante |
| Receptor ($x = L$) | $C(L, t) = C_{receptor}(t)$ | Medido experimentalmente en PAMPA |
| Inicial ($t = 0$) | $C(x, 0) = 0$ para $x > 0$ | Solo el donante tiene fármaco inicialmente |

---

## 6. Interpretación Biológica del Factor de Modulación

El factor $\text{softplus}(\mathcal{N}_\theta(\mathbf{m}, \boldsymbol{\phi}))$:

- **= 1**: El ambiente biológico no modifica la difusión pasiva (comportamiento PAMPA puro)
- **> 1**: Transporte activo facilitado (transportadores SLC de influx dominan)
- **< 1**: Eflujo o metabolismo presistémico (ABC efflux o CYP metabolismo dominan)

El gradiente $\partial D_{eff}/\partial \boldsymbol{\phi}$ identifica qué genes ADME específicos son responsables de la modulación para cada molécula.

---

## 7. Vector Genómico $\boldsymbol{\phi}$

Composición (46 genes, 4 familias):

| Familia | Genes | Rol Biológico | Efecto esperado |
|---|---|---|---|
| **SLC** (19 genes) | PEPT1, OCT1, OATP2B1, ... | Influx transporters | Aumenta $D_{eff}$ |
| **ABC** (8 genes) | P-gp, MRP2, BCRP, ... | Efflux transporters | Disminuye $D_{eff}$ |
| **CYP** (10 genes) | CYP3A4, CYP2C9, ... | Metabolismo fase I | Disminuye $D_{eff}$ |
| **UGT** (9 genes) | UGT1A1, UGT2B7, ... | Metabolismo fase II | Disminuye $D_{eff}$ |

Cada valor $\phi_k$ representa la expresión normalizada (z-score) del gen $k$ en un tipo celular intestinal específico (ej. Enterocito), obtenido del promedio de scRNA-seq.
