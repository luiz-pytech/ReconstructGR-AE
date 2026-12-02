# ReconstructGR-AE · Gamma Ray em espaço latente

Repositório: <https://github.com/luiz-pytech/ReconstructGR-AE>

Autoencoder convolucional 1D que comprime janelas de perfis de Gamma Ray (GR) em um espaço latente de poucas dimensões, onde o K-Means encontra, sem rótulos, as formas clássicas de perfil de poço.

**Autor:** Luiz Felipe de Souza Silva
**Disciplina:** PPGEEC2327 · Tópicos Especiais em Processamento Inteligente da Informação
**Contexto:** projeto final de Machine Learning aplicado à Geofísica.

## Resumo

- Uma janela de ~10 m de GR (64 amostras) cabe em **8 números** com **R² = 0,97** em poços nunca vistos no treino.
- Na compressão, o autoencoder supera o PCA só com resumos pequenos (2–3% menos RMSE com `d` = 4 e 8). Com `d` ≥ 16, o PCA é melhor.
- A vantagem do autoencoder está na **organização do espaço latente**. O K-Means encontra grupos muito mais separados e estáveis nele do que no espaço do PCA.
- Com as janelas centralizadas, os grupos correspondem a **quatro formas de perfil**: plana, funil, sino e pico central. Eles se repetem nos poços de teste e não dependem de poços específicos.

## Problema

Perfis de poço são curvas longas e contínuas, e a forma da curva de GR reflete a rocha: folhelhos dão GR alto, arenitos dão GR baixo. Ler essas formas trecho a trecho é lento e subjetivo, e não existem rótulos prontos. O projeto investiga duas perguntas:

1. Uma janela de 64 amostras de GR pode ser resumida em poucos números sem perder a forma?
2. Esses resumos formam grupos com significado, ou só reconhecem o poço de origem?

| # | Pergunta | Método |
|---|---|---|
| E1 | Quanto dá para comprimir? | Autoencoder com gargalo `d` ∈ {2, 4, 8, 16, 32} versus PCA de mesma dimensão |
| E2 | Existem grupos no espaço latente? | K-Means, `k` de 2 a 10, com silhueta, Davies-Bouldin, Calinski-Harabasz e estabilidade |
| E3 | O que cada grupo representa? | Forma média dos grupos, perfil colorido por grupo, t-SNE |
| E4 | Os grupos são padrões da curva ou só o poço? | Distribuição dos grupos por poço (V de Cramér, concentração por poço) |

## Dados

A base é um acervo real do setor: 82 poços com perfis em formato DLIS, dos quais 74 têm curva de GR utilizável. **Os dados são privados e não fazem parte do repositório.** Pelo mesmo motivo, os notebooks são publicados sem saídas, e as figuras deste README mostram apenas resultados agregados.

O DLIS (padrão API RP 66) é o formato binário usado pela indústria para perfis de poço. Cada arquivo tem um ou mais *frames*: tabelas com um canal de profundidade como índice e um canal por curva medida (GR, caliper, resistividade, densidade…). O leitor (`gamma_ray_loader.py`) usa a biblioteca `dlisio` e faz o seguinte:
- procura o canal de GR entre os mnemônicos usuais (`GR`, `GRC`, `SGR`, `CGR`, `ECGR`, `GRD`, `HGR`);
- converte a profundidade para metros;
- descarta frames com amostragem fora da faixa típica.

O código espera os arquivos em:

```text
data/raw/gamma_ray/<poço>/dlis/*.dlis
```

Outro diretório pode ser indicado pela variável de ambiente `GR_DLIS_DIR`.

## Pipeline

```mermaid
flowchart LR
    A[DLIS] --> B[Curva GR<br/>por poço]
    B --> C[Reamostragem<br/>0,1524 m]
    C --> D[Z-score<br/>por poço]
    D --> E[Janelas<br/>64 amostras]
    E --> F[Autoencoder<br/>64 → d]
    F --> G[Espaço latente z]
    G --> H[K-Means]
    E -. linha de base .-> P[PCA 64 → d]
```

## Metodologia

**Pré-processamento** (`preprocessing.py`, `dataset.py`)
- Limpeza: ordenação, remoção de profundidades duplicadas, maior trecho contíguo válido, interpolação de pequenas lacunas e clipping nos percentis 0,1 e 99,9.
- **Reamostragem** para um passo único de 0,1524 m. Os poços vinham com passos de 0,051 a 0,200 m, de modo que uma janela de 64 amostras cobria de 3,3 a 12,8 m de rocha. Nos poços de passo fino, uma média móvel suaviza a curva antes da interpolação, para evitar *aliasing*.
- **Normalização por poço** (z-score): remove diferenças de calibração entre ferramentas e bacias. Por isso o espaço latente descreve o GR em relação à média do próprio poço, não o nível absoluto em API.
- **Janelas** de 64 amostras (~9,75 m) com *stride* 32 (metade de sobreposição): 19.818 janelas.
- **Separação por poço inteiro** (70/15/15, semente 42): 52 poços de treino, 11 de validação e 11 de teste (13.707, 2.939 e 3.172 janelas). As métricas medem a generalização para poços nunca vistos.
- **Centralização por janela** (`experiment.py`, só no notebook 04): cada janela tem sua própria média subtraída. Assim, o nível médio do GR sai da janela e sobra apenas a forma da curva. Esse é o pré-processamento do agrupamento por forma.

**Modelo** (`autoencoder.py`)

| Parte | Configuração |
|---|---|
| Encoder | 3 × [Conv1d kernel 5, stride 2 → BatchNorm → ReLU], canais 16 → 32 → 64; comprimento 64 → 8 |
| Gargalo | Linear(64 × 8 → `d`) gera o vetor latente `z` |
| Decoder | Linear(`d` → 64 × 8) → ReLU, depois 3 × [interpolação linear ×2 → Conv1d kernel 5], canais 64 → 32 → 16 → 1. Os dois primeiros blocos têm BatchNorm → ReLU; o último é linear, para permitir saída negativa (os dados estão em z-score) |
| Treino | MSE, Adam (lr 0,001), batch 128, até 100 épocas, early stopping na validação (paciência 10) |
| Tamanho | ~35 mil parâmetros com `d` = 8 |

O decoder usa interpolação seguida de convolução em vez de `ConvTranspose1d`, para evitar o *checkerboard artifact* (Odena, Dumoulin e Olah, 2016).

**Linha de base** (`baselines.py`): PCA com o mesmo número de componentes `d`, ajustado nas janelas de treino.

**Agrupamento** (`clustering.py`): o vetor latente é padronizado com média e desvio do treino, e o K-Means usa `n_init` = 10. As métricas são calculadas para cada `k`:
- silhueta, com amostra de 10 mil pontos;
- Davies-Bouldin;
- Calinski-Harabasz;
- estabilidade: ARI médio entre execuções com as sementes 0, 1 e 2.

No E4, a dependência entre grupo e poço é medida pelo V de Cramér, pela maior fração de um único poço em cada grupo e pelo número de poços necessários para somar 80% das janelas do grupo.

## Resultados

### E1 · Compressão (poços de teste, erros em API)

![Erro de reconstrução por dimensão latente](docs/figures/compressao.png)

| `d` | RMSE autoencoder | RMSE PCA | R² autoencoder | R² PCA |
|---|---|---|---|---|
| 2 | 13,04 | **13,00** | 0,888 | 0,889 |
| 4 | **10,14** | 10,43 | 0,932 | 0,929 |
| 8 | **6,60** | 6,73 | 0,971 | 0,970 |
| 16 | 4,05 | **3,15** | 0,989 | 0,993 |
| 32 | 2,32 | **1,19** | 0,996 | 0,999 |

A vantagem do autoencoder com `d` = 4 e 8 vale para o RMSE. No MAE, o PCA empata ou fica um pouco à frente (com `d` = 8: 3,40 API contra 3,52 do autoencoder). Ou seja, o autoencoder erra menos nos desvios grandes, mas não no erro típico.

O modelo com `d` = 32 chegou ao limite de 100 épocas ainda melhorando, então está subtreinado. Os agrupamentos usam `d` = 8.

### E2 e E3 · Grupos com as janelas normalizadas por poço (`03_espaco_latente.ipynb`)

O melhor agrupamento tem `k` = 2:

| Métrica | Autoencoder | PCA |
|---|---|---|
| Silhueta | **0,34** | 0,13 |
| Davies-Bouldin | **1,11** | 2,75 |
| Estabilidade (ARI) | **0,997** | 0,84 |

Os dois grupos separam as janelas pelo nível do GR em relação à média do poço:
- abaixo da média: 38 API em média, trechos mais arenosos; 44,8% das janelas no treino e 44,0% no teste;
- acima da média: 72 API em média, trechos mais argilosos; 55,2% no treino e 56,0% no teste.

O resultado é consistente, mas o nível domina o espaço latente e esconde as formas da curva.

### E2 e E3 · Grupos por forma, com as janelas centralizadas (`04_agrupamento_por_forma.ipynb`)

Cada janela tem sua própria média subtraída, e um novo autoencoder (`d` = 8) é treinado com essas janelas. A reconstrução, já com a média devolvida, tem RMSE de 5,68 API (R² 0,979), contra 6,08 API do PCA.

![Silhueta e estabilidade por número de grupos](docs/figures/varredura_k.png)

| `k` | Silhueta AE | Estabilidade AE | Silhueta PCA | Estabilidade PCA |
|---|---|---|---|---|
| 2 | 0,38 | 0,995 | 0,11 | 0,44 |
| 3 | 0,37 | 0,993 | 0,14 | 0,42 |
| **4** | **0,36** | **0,989** | 0,16 | 0,29 |
| 5 | 0,18 | 0,73 | 0,20 | 0,49 |

Escolhemos `k` = 4, o maior `k` ainda estável. Os quatro grupos correspondem a formas clássicas de perfil:

![Forma média dos quatro grupos nos poços de teste](docs/figures/formas_teste.png)

| Grupo | Forma média | Leitura geológica | % treino | % teste |
|---|---|---|---|---|
| plana | GR constante na janela | pacote homogêneo (bloco) | 74,2 | 67,7 |
| funil | GR aumenta com a profundidade | mais limpo no topo, mais argiloso na base | 10,5 | 13,0 |
| sino | GR diminui com a profundidade | mais argiloso no topo, mais limpo na base | 7,9 | 9,8 |
| pico central | GR alto no meio da janela | camada argilosa fina intercalada | 7,4 | 9,5 |

Os nomes são uma interpretação visual da forma média; o modelo não recebeu nenhum rótulo.

### E4 · Dependência do poço

| Agrupamento | V de Cramér (treino / teste) | Maior fatia de um poço | Poços para somar 80% do grupo |
|---|---|---|---|
| Por nível (`k` = 2) | 0,18 / 0,17 | 6,2% | 30 a 32 de 52 |
| Por forma (`k` = 4) | 0,20 / 0,14 | 6,1% | 27 a 29 de 52 |

Nenhum poço passa de ~6% de um grupo. Os grupos descrevem padrões que se repetem entre poços, não a assinatura de um poço ou de uma ferramenta.

## Como reproduzir

Testado com Python 3.13 em CPU (não precisa de GPU).

```bash
git clone https://github.com/luiz-pytech/ReconstructGR-AE.git
cd ReconstructGR-AE
python -m venv .venv
.venv\Scripts\activate          # Windows (PowerShell/cmd)
# source .venv/bin/activate     # Linux/macOS
pip install -r requirements.txt
```

Os comandos abaixo supõem o ambiente virtual ativado e a raiz do repositório como diretório atual.

1. Extrair as curvas GR dos DLIS para o cache (`data/processed/curves/`) e gerar o resumo dos poços (`data/processed/resumo_pocos.csv`). Isso é feito uma única vez:

   ```bash
   python scripts/extrair_curvas.py                       # extrai só o que ainda não está em cache
   python scripts/extrair_curvas.py --overwrite           # reextrai todos os poços
   python scripts/extrair_curvas.py --dlis-dir <caminho>  # lê os DLIS de outro diretório
   ```

   O diretório dos DLIS também pode ser indicado pela variável de ambiente `GR_DLIS_DIR`. O `--dlis-dir` tem prioridade sobre ela.

2. Abrir o Jupyter (`jupyter lab`) e rodar os notebooks na ordem. Cada notebook precisa ter `notebooks/` como diretório de trabalho, que é o padrão do Jupyter. Todos recalculam o mesmo split a partir do cache, com os parâmetros de `config.py`. O 03 depende do modelo `d` = 8 treinado no 02; o 04 treina o próprio modelo.

   | Notebook | Conteúdo |
   |---|---|
   | `01_exploracao.ipynb` | resumo dos poços, passos de amostragem, reamostragem, split e exemplos de janelas |
   | `02_compressao.ipynb` | treino dos autoencoders para cada `d`, comparação com PCA (E1) |
   | `03_espaco_latente.ipynb` | E2, E3 e E4 com as janelas normalizadas por poço |
   | `04_agrupamento_por_forma.ipynb` | E2, E3 e E4 com as janelas centralizadas |

Os modelos são salvos em `models/` e reaproveitados nas execuções seguintes. Para treinar de novo, use `RETREINAR = True` nos notebooks 02 e 04. Métricas e figuras são gravadas em `results/`. Todas as etapas usam a semente 42.

## Estrutura

```text
ReconstructGR-AE/
├── README.md
├── requirements.txt
├── docs/figures/            # figuras agregadas usadas neste README
├── notebooks/               # 01 a 04 (publicados sem saídas)
├── scripts/
│   └── extrair_curvas.py    # DLIS → cache de curvas GR
└── src/gr_latent/
    ├── config.py            # caminhos e hiperparâmetros
    ├── gamma_ray_loader.py  # leitura do canal GR em DLIS
    ├── preprocessing.py     # limpeza da curva
    ├── windowing.py         # janelamento
    ├── dataset.py           # cache, reamostragem, split por poço, janelas normalizadas
    ├── autoencoder.py       # autoencoder com gargalo, treino, encode/reconstruct
    ├── baselines.py         # PCA
    ├── metrics.py           # MAE, RMSE, R²
    ├── clustering.py        # K-Means, métricas e controle por poço
    ├── experiment.py        # carregamento dos splits, caminhos dos modelos, centralização
    └── plots.py             # gráficos
```

Ficam fora do git (`.gitignore`): `data/` (DLIS e curvas extraídas), `models/` e `results/`.

## Limitações e próximos passos

- Não há rótulos geológicos: a interpretação dos grupos é visual e qualitativa. Um próximo passo é comparar os grupos com a litologia descrita nos perfis compostos.
- A normalização por poço descarta o nível absoluto do GR.
- Só a curva de GR é usada; outras curvas (densidade, resistividade) podem enriquecer o espaço latente.
- O modelo com `d` = 32 precisa de mais épocas.

## Origem do código

A leitura de DLIS e o pré-processamento foram reaproveitados de um trabalho anterior da disciplina DCA3606. A contribuição deste projeto é o autoencoder com gargalo, a análise de compressão e o agrupamento no espaço latente.

## Referências

- Odena, A., Dumoulin, V. e Olah, C. (2016). *Deconvolution and Checkerboard Artifacts*. Distill.
- Hinton, G. E. e Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural networks. *Science*, 313(5786), 504–507.
- Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.
