# Trabalho II - Probabilidade e Estatística

Trabalho da disciplina de Probabilidade e Estatística (GEX1444 - UFFS, Prof. Pedro Tauã).
Aluno: Enzo Luigi Romani

São funções em Python para resolver os problemas de estimação de parâmetros e testes de hipóteses vistos nas aulas 7 a 11: intervalos de confiança, testes de hipóteses, erro tipo II, tamanho de amostra e regressão linear.

Não tem menu nem interface: os dados entram pelos parâmetros das funções e cada função devolve um dicionário com os resultados. Assim dá para usar as funções em qualquer outro programa com `import`.

## Funcionalidades

**Parte A - Intervalos de confiança**
- média com variância conhecida e desconhecida
- proporção (com o fator de correção quando N < 20n)
- variância
- diferença entre duas médias, diferença entre duas proporções e razão entre duas variâncias (os mesmos parâmetros comparados nos testes)

**Parte B - Testes de hipóteses** (bilateral, unilateral à esquerda e à direita)
- uma média contra um valor padrão
- duas médias com variâncias conhecidas, desconhecidas iguais e desconhecidas diferentes
- duas médias com amostras pareadas
- uma proporção contra um valor padrão e comparação de duas proporções
- uma variância contra um valor padrão e homogeneidade de duas variâncias (teste F)

**Parte C - Erros e tamanho de amostra**
- probabilidade do erro tipo II (β) e poder do teste
- tamanho mínimo de amostra a partir de α e β (média, proporção e variância)
- tamanho de amostra a partir do erro máximo E0 do intervalo (média e proporção)

**Parte D - Regressão linear** (pedido extra do professor)
- coeficiente de correlação de Pearson e teste de H0: ρ = 0
- reta de mínimos quadrados, R², teste e IC para a inclinação β1, previsão e gráfico

## Organização dos arquivos

```
trabalho2/
├── intervalos.py     # Parte A
├── testes.py         # Parte B
├── erros.py          # Parte C
├── regressao.py      # Parte D
├── exemplos.py       # resolve os exemplos das aulas usando as funções
├── validacao.py      # confere os resultados com os valores dos slides
├── requirements.txt
└── README.md
```

## Dependências e como executar

Precisa do Python 3 (testei no 3.14 no Windows e no 3.12 no Linux) e das bibliotecas:

- `scipy`: valores das distribuições Z, t, qui-quadrado e F (substitui as tabelas)
- `numpy`: vem junto com o scipy
- `matplotlib`: só para o gráfico da regressão

```
pip install -r requirements.txt
python exemplos.py      # mostra os exemplos das aulas resolvidos
python validacao.py     # compara com os resultados dos slides (deve terminar com "Tudo certo")
```

O `exemplos.py` também salva o gráfico da regressão em `grafico_regressao.png`.

## Como a distribuição é escolhida

Segue as regras das aulas:

| Situação | Distribuição |
|---|---|
| Média com σ conhecido | Z |
| Média com σ desconhecido e n > 30 (usa S no lugar de σ) | Z |
| Média com σ desconhecido e n ≤ 30 | t com n - 1 gl |
| Proporção (uma ou duas) | Z (aproximação da binomial) |
| Duas médias com σ1 e σ2 conhecidos | Z |
| Duas médias com variâncias desconhecidas e iguais | t com n1 + n2 - 2 gl (S² combinado) |
| Duas médias com variâncias desconhecidas e diferentes | t com gl de Welch |
| Amostras pareadas | t com n - 1 gl |
| Uma variância | qui-quadrado com n - 1 gl |
| Duas variâncias | F |
| Correlação e inclinação da reta | t com n - 2 gl |

Em duas médias com variâncias desconhecidas, se o parâmetro `variancias_iguais` não for informado, a função faz primeiro o teste F (bilateral, com o mesmo α) para decidir entre "iguais" e "diferentes".

Na proporção e na média, se for passado o tamanho da população `N` e N < 20n, o erro padrão é multiplicado por √((N - n)/(N - 1)).

## Funções disponíveis

Os níveis são sempre em decimal: `0.95` para 95% de confiança e `0.05` para 5% de significância.
O parâmetro `alternativa` dos testes pode ser `"bilateral"`, `"esquerda"` ou `"direita"`, e define H1 (≠, < ou >). H0 é montada com o valor de referência que o usuário passar (`mu0`, `p0`, `variancia0`).

Se algum valor for inválido (n negativo, nível 95 em vez de 0.95, alternativa escrita errada...) a função dá `ValueError` com uma mensagem explicando o problema.

### intervalos.py

| Função | Parâmetros |
|---|---|
| `ic_media(n, media, nivel_confianca, desvio_pop=None, desvio_amostral=None, N=None)` | informar `desvio_pop` (σ) **ou** `desvio_amostral` (S); `N` opcional |
| `ic_proporcao(n, sucessos, nivel_confianca, N=None)` | `sucessos`: quantos da amostra têm o atributo |
| `ic_variancia(n, variancia_amostral, nivel_confianca)` | `variancia_amostral`: S² |
| `ic_duas_medias(n1, media1, n2, media2, nivel_confianca, desvio_pop1=None, desvio_pop2=None, desvio_amostral1=None, desvio_amostral2=None, variancias_iguais=None)` | IC de μ1 - μ2, com a mesma escolha de distribuição do `teste_duas_medias` |
| `ic_duas_proporcoes(n1, sucessos1, n2, sucessos2, nivel_confianca)` | IC de p1 - p2 |
| `ic_razao_variancias(n1, variancia1, n2, variancia2, nivel_confianca)` | IC de σ1²/σ2² (distribuição F) |
| `resumo_amostra(dados)` | lista de valores; devolve `n`, `media`, `desvio` e `variancia` |
| `mostra_ic(resultado)` | imprime o resultado de um IC |

**Retorno dos ICs:** `estimativa_pontual`, `margem_erro`, `limite_inferior`, `limite_superior`, `distribuicao`, `motivo` (por que aquela distribuição), `valor_critico` e `erro_padrao`. No IC da proporção também tem `aviso`, quando np ou n(1 - p) ≤ 5.

No IC da variância e no da razão de variâncias o intervalo não é simétrico, então `margem_erro` é uma dupla: (distância até o limite inferior, distância até o superior).

Os ICs de duas amostras são o outro lado dos testes (aula 10): com o mesmo α, o teste bilateral rejeita H0 exatamente quando o valor de H0 (0 para as diferenças, 1 para a razão de variâncias) fica fora do intervalo.

### testes.py

| Função | Parâmetros |
|---|---|
| `teste_media(n, media, mu0, alfa=0.05, alternativa="bilateral", desvio_pop=None, desvio_amostral=None)` | `mu0`: valor padrão |
| `teste_duas_medias(n1, media1, n2, media2, alfa=0.05, alternativa="bilateral", desvio_pop1=None, desvio_pop2=None, desvio_amostral1=None, desvio_amostral2=None, variancias_iguais=None)` | os dois σ **ou** os dois S |
| `teste_pareado(dados1, dados2, alfa=0.05, alternativa="bilateral")` | listas do mesmo tamanho; usa d = dados1 - dados2 |
| `teste_proporcao(n, sucessos, p0, alfa=0.05, alternativa="bilateral")` | `p0`: proporção de H0 |
| `teste_duas_proporcoes(n1, sucessos1, n2, sucessos2, alfa=0.05, alternativa="bilateral")` | |
| `teste_variancia(n, variancia_amostral, variancia0, alfa=0.05, alternativa="bilateral")` | `variancia0`: σ0² |
| `teste_duas_variancias(n1, variancia1, n2, variancia2, alfa=0.05, alternativa="bilateral")` | S1² e S2² |
| `mostra_teste(resultado)` | imprime o resultado de um teste |

**Retorno dos testes:** `h0`, `h1`, `estatistica`, `valor_critico` (uma dupla no bilateral), `p_valor`, `rejeita_h0` (True/False), `conclusao` (texto), `distribuicao`, `motivo` e `alfa`.

No teste F bilateral a estatística é sempre a variância maior sobre a menor, comparada com F(α/2). No unilateral, a variância que H1 diz ser maior vai no numerador e compara com F(α).

### erros.py

| Função | O que calcula |
|---|---|
| `erro_tipo2(mu0, mu_real, desvio, n, alfa=0.05, alternativa="bilateral")` | β para o teste de uma média com σ conhecido. Devolve `regiao_aceitacao`, `z_padronizado`, `beta` e `poder` |
| `tamanho_amostra_media(mu0, mu_real, alfa, beta, alternativa="bilateral", desvio_pop=None, desvio_amostral=None, n_piloto=None)` | n mínimo. Com σ usa Z; sem σ usa S e t da amostra piloto e devolve também `faltam_coletar` |
| `tamanho_amostra_proporcao(p0, p_real, alfa, beta, alternativa="bilateral")` | n mínimo |
| `tamanho_amostra_variancia(variancia0, variancia_real, alfa, beta, alternativa="bilateral")` | n mínimo (aproximação de Guenther) |
| `tamanho_amostra_ic_media(erro_max, nivel_confianca, desvio_pop=None, desvio_amostral=None, n_piloto=None)` | n para um IC com erro máximo E0 |
| `tamanho_amostra_ic_proporcao(erro_max, nivel_confianca, p_estimado=None)` | n para um IC com erro máximo E0 (sem `p_estimado` usa 0,5) |

As funções de tamanho de amostra devolvem `n_calculado` (o valor da fórmula) e `n` (arredondado para cima).

### regressao.py

| Função | O que faz |
|---|---|
| `correlacao(x, y)` | coeficiente r de Pearson |
| `teste_correlacao(r, n, alfa=0.05, alternativa="bilateral")` | teste de H0: ρ = 0 (mesmo retorno dos outros testes) |
| `regressao_linear(x, y, alfa=0.05)` | ajusta ŷ = b0 + b1·x e devolve `b0`, `b1`, `equacao`, `r`, `r2`, `sq_total`, `sq_erro`, `t_calculado`, `t_critico`, `p_valor`, `ic_b1`, `rejeita_h0` e `conclusao` |
| `prever(modelo, x)` | ŷ para um novo x |
| `grafico_regressao(x, y, modelo, titulo, nome_x, nome_y, arquivo=None)` | diagrama de dispersão com a reta; com `arquivo` salva a imagem |
| `mostra_regressao(modelo)` | imprime o resultado da regressão |

## Exemplos de uso

Todos os exemplos abaixo são das aulas e estão no `exemplos.py`.

**Intervalo de confiança** - cerveja (aula 07): σ = 4,5 ml, 81 latas, média 346 ml, 95%

```python
from intervalos import ic_media, mostra_ic

r = ic_media(n=81, media=346, nivel_confianca=0.95, desvio_pop=4.5)
print(r["limite_inferior"], r["limite_superior"])   # 345.02  346.98
mostra_ic(r)
```

Quando só se tem os dados da amostra (potência dos aparelhos, aula 07):

```python
from intervalos import ic_media, resumo_amostra

dados = [26.7, 25.8, 24.0, 24.9, 26.4, 25.9, 24.4, 21.7, 24.1, 25.9, 27.3, 26.9, 27.3, 24.8, 23.6]
resumo = resumo_amostra(dados)
r = ic_media(resumo["n"], resumo["media"], 0.95, desvio_amostral=resumo["desvio"])
print(r["distribuicao"], r["limite_inferior"], r["limite_superior"])   # t  24.44  26.19
```

**Teste de hipótese** - renderização (aula 09): μ0 = 0,85 s, n = 8, x̄ = 0,87, s = 0,010, α = 5%

```python
from testes import teste_media, mostra_teste

r = teste_media(n=8, media=0.87, mu0=0.85, alfa=0.05, alternativa="bilateral", desvio_amostral=0.010)
print(r["estatistica"], r["rejeita_h0"])   # 5.657  True
mostra_teste(r)
```

Variância (sistema de autenticação, aula 09), H1: σ² > 100:

```python
from testes import teste_variancia

r = teste_variancia(n=16, variancia_amostral=169, variancia0=100, alfa=0.05, alternativa="direita")
print(r["estatistica"], r["valor_critico"])   # 25.35  24.996  -> rejeita H0
```

IC para a razão de variâncias (concreto, aula 09): se o intervalo não contém 1, as variâncias são diferentes:

```python
from intervalos import ic_razao_variancias

r = ic_razao_variancias(n1=5, variancia1=17.3, n2=5, variancia2=2.5, nivel_confianca=0.90)
print(r["limite_inferior"], r["limite_superior"])   # 1.08  44.21  -> não contém 1
```

Duas médias sem saber se as variâncias são iguais (o teste F decide):

```python
from testes import teste_duas_medias

r = teste_duas_medias(n1=5, media1=55.6, n2=5, media2=53.0, alfa=0.10,
                      desvio_amostral1=17.3 ** 0.5, desvio_amostral2=2.5 ** 0.5)
print(r["motivo"])   # variâncias desconhecidas e diferentes (decidido pelo teste F, F = 6.9200), gl = 5.13
```

**Erro tipo II e tamanho de amostra** (aula 10)

```python
from erros import erro_tipo2, tamanho_amostra_media

r = erro_tipo2(mu0=53, mu_real=56, desvio=4, n=15, alfa=0.05, alternativa="bilateral")
print(r["regiao_aceitacao"], r["beta"])   # (50.976, 55.024)  0.172

r = tamanho_amostra_media(mu0=127, mu_real=120, alfa=0.05, beta=0.10, alternativa="esquerda", desvio_pop=10)
print(r["n_calculado"], r["n"])   # 17.48  18 lâmpadas
```

**Regressão linear** - rendimento do combustível (aula 11)

```python
from regressao import regressao_linear, prever, grafico_regressao

meses = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
rendimento = [10.7, 10.9, 10.8, 9.3, 9.5, 10.4, 9, 9.3, 7.6, 7.6, 7.9, 7.7]

modelo = regressao_linear(meses, rendimento)
print(modelo["equacao"], modelo["r2"])   # ŷ = 11.3364 + (-0.3248) x   0.8226
print(prever(modelo, 13))                # 7.11
grafico_regressao(meses, rendimento, modelo)   # abre o gráfico
```

## Validação

O `validacao.py` roda 160 verificações: os exemplos resolvidos nos slides, comparações com funções prontas do scipy (`ttest_ind_from_stats`, `ttest_rel`, `linregress`), testes à esquerda, à direita e bilaterais, níveis diferentes e entradas inválidas. Também confere que a decisão pelo valor crítico e pelo p-valor é sempre a mesma, e que IC e teste bilateral levam à mesma conclusão.

Algumas diferenças que apareceram em relação aos slides:

- **Cerveja (aula 07):** o cálculo do slide dá E = 0,98, mas o quadro de interpretação fala em 0,65. O código dá 0,98.
- **Potência (aula 07):** o slide usa S = 1,59, mas o desvio dos 15 dados é 1,5788. Os limites arredondados quase não mudam (24,44 em vez de 24,43).
- **Correlação (aula 11):** o texto fala em "2 graus de liberdade" no teste de β1, mas a fórmula usa n - 2, que é o que está implementado.
- **R² do combustível (aula 11):** o slide arredonda b0 = 11,34 e b1 = -0,325 antes de calcular o SQE e chega em R² = 0,8381. Com os coeficientes sem arredondar dá 0,8226 (igual a r²). A validação mostra as duas contas.
- **Tamanho de amostra da variância (aula 10):** na fórmula ½((z_α + z_β)/ln F)² + 1, usando F = σ²/σ0² o n fica 4 vezes menor que o necessário. Conferindo com o cálculo exato pela qui-quadrado, a fórmula só bate usando a razão dos desvios (σ/σ0). Exemplo: H0: σ² = 100 contra σ² = 200, α = 5%, β = 10% → n = 37 (com n = 10, o β real seria 0,51).
