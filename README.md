# MEF axissimétrico para pavimento flexível

Site: **https://SEU-USUARIO.github.io/mef-pavimento/** (troque SEU-USUARIO pelo seu usuário do GitHub)

Programa em Python (`mef_pavimento.py`) que calcula deslocamentos, tensões,
deformações e energia de deformação dentro de um pavimento em camadas sob a
carga de uma roda, e faz a ponderação pela área das zonas de compressão,
tração e cisalhamento.

## Usar no navegador

Abra o site, mude carga, camadas (espessura, E, ν) e clique em **Calcular**.
O mesmo `mef_pavimento.py` roda dentro do navegador (Pyodide, Python em
WebAssembly): nada é instalado. Na primeira visita o navegador baixa o Python
e as bibliotecas (~30 MB, alguns segundos); depois cada cálculo leva ~5–15 s.
Os resultados abertos de início são os do caso padrão, pré-calculados na pasta
`exemplo/`.

### Temperatura e janela dos gráficos

* **Temperatura**: marque "Calcular o E do revestimento pela temperatura". O
  módulo segue log₁₀E = log₁₀E_ref − k·(T − T_ref) (padrão: 3000 MPa a 25 °C,
  k = 0,03/°C, ou seja, o módulo cai à metade a cada ~10 °C). Se você colar os
  pontos do seu ensaio (T e E, um por linha), o programa interpola log E entre eles.
* **Janela**: escolha a largura r e a profundidade z mostradas e clique em
  "Aplicar janela"; as figuras são redesenhadas sem refazer o cálculo.
* **Zoom**: clique numa figura para abrir em tela cheia; rolagem/pinça dá zoom,
  arrastar move, duplo clique ajusta.

No JSON, as chaves equivalentes são `"temperatura": {"T_C": 40, "E_ref_MPa": 3000,
"T_ref_C": 25, "k_log_por_C": 0.03, "ensaio": [[10, 9000], [25, 3500]]}` e
`"graficos": {"r_max_m": 0.5, "z_max_m": 0.5}`.

### Comparar simulações

Depois de cada cálculo, dê um nome e clique em **Salvar para comparar**. A aba
**Comparar** mostra uma tabela e gráficos de D0, εt máx., εv no topo do
subleito, energia total e de qualquer grandeza num ponto de leitura, com a
diferença em % em relação à 1ª simulação (a referência; use ↑ para trocar).
"usar dados" põe os dados de uma simulação de volta no formulário, e "Baixar
comparação (CSV)" exporta tudo. As simulações ficam guardadas no navegador.

### Série de simulações

No quadro "Série de simulações" escolha o parâmetro (temperatura do
revestimento ou o E de qualquer camada) e uma lista de valores; o site roda
um cálculo para cada valor e salva todos na aba Comparar.

### Pontos de leitura

Por padrão os resultados são lidos no eixo da roda (r = 0): deflexão na
superfície, fibra inferior do revestimento e topo do subleito. No quadro
"Pontos de leitura" você muda r e a profundidade de cada ponto (referência +
Δz, que acompanha as espessuras) e inclui outros pontos. Para cada ponto saem
w, u_r, εr, εθ, εz, γrz, σr, σθ, σz, τrz, τmax e W (tabela no site e `pontos.csv`),
e o número do ponto aparece na figura da malha deformada.

No JSON: `"pontos": [{"nome": "borda da roda", "r_m": 0.108, "ref": "fundo:0", "dz_m": 0}]`,
com `ref` = `superficie`, `fundo:i`, `topo:i` (i = índice da camada; `topo:-1` = subleito) ou `absoluto`.

### Interfaces entre camadas (Goodman)

Cada interface pode ser **colada** (nós compartilhados, aderência total) ou
**Goodman**: elemento de interface de espessura nula, quadrático (6 nós), com
τ = Kt·Δu_r e σn = Kn·Δw (Δ = deslocamento da camada de baixo − de cima),
Kt e Kn em MPa/mm. Kt muito alto reproduz a interface colada; Kt = 0 é lisa.
Saídas: deslizamento, τ e σn ao longo de r (figura `interfaces.png`) e a energia
armazenada nas interfaces, que entra no balanço de energia.

No JSON: `"interfaces": [{"tipo": "goodman", "kt_MPa_mm": 1, "kn_MPa_mm": 10000}, {"tipo": "colada"}, {"tipo": "colada"}]`
(de cima para baixo; as que faltarem ficam coladas).

## Rodar no computador

```bash
pip install numpy scipy matplotlib
python mef_pavimento.py                     # dados padrão
python mef_pavimento.py exemplo_caso.json   # seus dados (edite o JSON)
python mef_pavimento.py --validar           # inclui a validação com Boussinesq
```

Saídas na pasta `resultados/`: `relatorio.txt`, `zonas.csv` e as figuras.

## Arquivos

| Arquivo | O que é |
|---|---|
| `index.html` | a página do site |
| `worker.js` | carrega o Python no navegador e roda o cálculo |
| `mef_pavimento.py` | o programa de elementos finitos |
| `exemplo_caso.json` | exemplo de arquivo de dados |
| `exemplo/` | resultados do caso padrão |

## Modelo

* **Axissimétrico (r, z)**: a roda é um círculo de raio *a* com pressão
  uniforme *q* (padrão: 20,5 kN por roda, q = 0,56 MPa → a = 10,8 cm).
* **Elementos Q9** (quadriláteros de 9 nós) com integração de Gauss 3×3:
  representam bem a flexão do revestimento fino e não travam com ν ≈ 0,45.
* Camadas aderidas, elástico-linear isotrópico.
  Contornos: u_r = 0 no eixo e na borda r = R; fundo z = H engastado.
* **Convenção: tração positiva, compressão negativa.** z cresce para baixo.

## O que é calculado

| Grandeza | Definição |
|---|---|
| Deslocamentos | u_r, w (deflexão); bacia de deflexão e D0 |
| Tensões | σr, σz, σθ, τrz; principais σ1 ≥ σ2 ≥ σ3 (σθ incluída) |
| Cisalhamento máximo | τmax = (σ1 − σ3)/2 |
| Energia de deformação | W = ½ σ:ε = ∫σ dε (material linear), dividida em volumétrica e distorcional; U = ∫W dV |
| Respostas críticas | εt na fibra inferior do revestimento, εv no topo do subleito |

### Zonas e ponderação pela área

Em cada camada, cada ponto de Gauss é classificado (as zonas podem se sobrepor):

* **Tração**: σ1 ≥ 10% do maior σ1 da camada
* **Compressão**: σ3 ≤ 10% do menor σ3 da camada
* **Cisalhamento**: τmax ≥ 50% do maior τmax da camada

As frações ficam em `"zonas"` no JSON. Para cada zona, o programa integra:

* área da seção r–z: A = ∫dA, e volume de revolução V = ∫2πr dA
* médias **ponderadas pela área**: ε̄ = ∫ε dA / ∫dA (ε1, ε3, γmax, σ1, τmax)
* média ponderada pelo volume e a **energia na zona** U = ∫W dV, com a
  fração da energia da camada que ela concentra

A área (seção r–z) dá o "tamanho" da zona no desenho em corte. O volume pesa
cada ponto pela circunferência 2πr, que é o que conta fisicamente para a energia.

## Verificações

* **Boussinesq** (semi-espaço homogêneo, carga circular): deflexão no centro com
  erro de 0,13%; σz e σr no eixo com erro máximo < 1% de q.
* **Balanço de energia**: ½∫q·w dA (trabalho externo) = ∫W dV (energia interna),
  3,505 J × 3,506 J no caso padrão.

## Limitações

* Elástico-linear: camadas granulares aparecem com pequena tração (no real, não
  resistem a tração). Um passo seguinte seria módulo dependente da tensão
  (modelo resiliente k–θ) ou zerar a tração por iteração.
* Carga estática de uma roda. Rodado duplo ou eixo completo exige modelo 3D
  ou superposição.
* Sem viscoelasticidade (temperatura e velocidade) no revestimento.
