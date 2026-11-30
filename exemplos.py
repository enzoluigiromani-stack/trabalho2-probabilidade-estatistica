# Exemplos de uso das funções, usando os problemas resolvidos nas aulas.
# Rodar com: python exemplos.py

import math
from intervalos import (ic_media, ic_proporcao, ic_variancia, resumo_amostra, mostra_ic,
                        ic_duas_medias, ic_duas_proporcoes, ic_razao_variancias)
from testes import (teste_media, teste_duas_medias, teste_pareado, teste_proporcao,
                    teste_duas_proporcoes, teste_variancia, teste_duas_variancias, mostra_teste)
from erros import (erro_tipo2, tamanho_amostra_media, tamanho_amostra_proporcao,
                   tamanho_amostra_variancia, tamanho_amostra_ic_media, tamanho_amostra_ic_proporcao)
from regressao import (correlacao, teste_correlacao, regressao_linear, prever,
                       grafico_regressao, mostra_regressao)


def exemplos_intervalos():
    print("========== PARTE A - INTERVALOS DE CONFIANÇA ==========\n")

    # cerveja (aula 07): σ = 4,5 ml conhecido, 81 latas, média 346 ml, 95%
    print("Cerveja - σ conhecido")
    mostra_ic(ic_media(n=81, media=346, nivel_confianca=0.95, desvio_pop=4.5))

    # potência (aula 07): só temos a amostra, σ desconhecido e n = 15
    dados = [26.7, 25.8, 24.0, 24.9, 26.4, 25.9, 24.4, 21.7, 24.1, 25.9, 27.3, 26.9, 27.3, 24.8, 23.6]
    resumo = resumo_amostra(dados)
    print("Potência dos aparelhos - σ desconhecido, n pequeno")
    mostra_ic(ic_media(n=resumo["n"], media=resumo["media"], nivel_confianca=0.95,
                       desvio_amostral=resumo["desvio"]))

    # latência da API (aula 10): σ desconhecido, mas n = 64 > 30
    print("Latência da API - σ desconhecido, n grande")
    mostra_ic(ic_media(n=64, media=142, nivel_confianca=0.95, desvio_amostral=24))

    # consumidores (aula 08): 180 de 300 consomem o produto, 99%
    print("Consumidores do produto")
    mostra_ic(ic_proporcao(n=300, sucessos=180, nivel_confianca=0.99))

    # mesmo caso, mas a população tem só 2000 pessoas (N < 20n)
    print("Consumidores do produto - população finita (N = 2000)")
    mostra_ic(ic_proporcao(n=300, sucessos=180, nivel_confianca=0.99, N=2000))

    # café (aula 08): 16 pacotes, S² = 169 g², 95%
    print("Pacotes de café - variância")
    mostra_ic(ic_variancia(n=16, variancia_amostral=169, nivel_confianca=0.95))

    # duas amostras: mesmos parâmetros comparados nos testes de hipóteses
    # concreto (aula 09): diferença entre as médias dos dois tipos, 90%
    print("Concreto - diferença entre duas médias (σ desconhecidos)")
    mostra_ic(ic_duas_medias(n1=5, media1=55.6, n2=5, media2=53.0, nivel_confianca=0.90,
                             desvio_amostral1=math.sqrt(17.3), desvio_amostral2=math.sqrt(2.5)))

    # revista (aula 09): diferença entre homens e mulheres, 95%
    print("Revista - diferença entre duas proporções")
    mostra_ic(ic_duas_proporcoes(n1=80, sucessos1=32, n2=50, sucessos2=26, nivel_confianca=0.95))

    # concreto (aula 09): razão entre as variâncias, 90%
    print("Concreto - razão entre duas variâncias")
    mostra_ic(ic_razao_variancias(n1=5, variancia1=17.3, n2=5, variancia2=2.5, nivel_confianca=0.90))


def exemplos_testes():
    print("========== PARTE B - TESTES DE HIPÓTESES ==========\n")

    # renderização (aula 09): o tempo médio mudou de 0,85 s?
    print("Renderização - uma média, σ desconhecido, bilateral")
    mostra_teste(teste_media(n=8, media=0.87, mu0=0.85, alfa=0.05, alternativa="bilateral",
                             desvio_amostral=0.010))

    # API (aula 10): a latência caiu de 150 ms?
    print("Latência da API - uma média, n > 30, unilateral à esquerda")
    mostra_teste(teste_media(n=64, media=142, mu0=150, alfa=0.05, alternativa="esquerda",
                             desvio_amostral=24))

    # duas médias com variâncias conhecidas
    print("Duas médias - variâncias conhecidas")
    mostra_teste(teste_duas_medias(n1=40, media1=52, n2=50, media2=50, alfa=0.05,
                                   alternativa="bilateral", desvio_pop1=4, desvio_pop2=5))

    # concreto (aula 09): as médias dos dois tipos são diferentes?
    # sem dizer se as variâncias são iguais -> a função decide pelo teste F
    print("Concreto - duas médias, variâncias desconhecidas (escolha pelo teste F)")
    mostra_teste(teste_duas_medias(n1=5, media1=55.6, n2=5, media2=53.0, alfa=0.10,
                                   alternativa="bilateral",
                                   desvio_amostral1=math.sqrt(17.3), desvio_amostral2=math.sqrt(2.5)))

    # busca no banco (aula 10): o algoritmo novo é mais rápido? (amostras pareadas)
    novo = [22, 21, 28, 30, 33, 33, 26, 24, 31, 22]
    atual = [25, 28, 26, 36, 32, 39, 28, 33, 30, 27]
    print("Algoritmo de busca - amostras pareadas (H1: tempo do novo < tempo do atual)")
    mostra_teste(teste_pareado(novo, atual, alfa=0.05, alternativa="esquerda"))

    # sobrevivência (aula 09): a proporção é 0,60?
    print("Sobrevivência até 70 anos - uma proporção")
    mostra_teste(teste_proporcao(n=1000, sucessos=530, p0=0.60, alfa=0.05, alternativa="bilateral"))

    # revista (aula 09): homens e mulheres gostam igualmente?
    print("Revista - duas proporções")
    mostra_teste(teste_duas_proporcoes(n1=80, sucessos1=32, n2=50, sucessos2=26, alfa=0.05,
                                       alternativa="bilateral"))

    # autenticação (aula 09): a variância passou de 100 ms²?
    print("Sistema de autenticação - uma variância, unilateral à direita")
    mostra_teste(teste_variancia(n=16, variancia_amostral=169, variancia0=100, alfa=0.05,
                                 alternativa="direita"))

    # concreto (aula 09): as variâncias são iguais?
    print("Concreto - homogeneidade de variâncias (teste F)")
    mostra_teste(teste_duas_variancias(n1=5, variancia1=17.3, n2=5, variancia2=2.5, alfa=0.10,
                                       alternativa="bilateral"))


def exemplos_erros():
    print("========== PARTE C - ERRO TIPO II E TAMANHO DE AMOSTRA ==========\n")

    # aula 10: H0: μ = 53, σ = 4, n = 15, α = 5%. Se na verdade μ = 56, qual a chance de não rejeitar H0?
    r = erro_tipo2(mu0=53, mu_real=56, desvio=4, n=15, alfa=0.05, alternativa="bilateral")
    print("Erro tipo II - H0: μ = 53, μ real = 56, n = 15, bilateral")
    print(f"  região de aceitação: [{r['regiao_aceitacao'][0]:.4f} ; {r['regiao_aceitacao'][1]:.4f}]")
    print(f"  em Z (com μ = 56):   [{r['z_padronizado'][0]:.4f} ; {r['z_padronizado'][1]:.4f}]")
    print(f"  β = {r['beta']:.4f}   poder = 1 - β = {r['poder']:.4f}\n")

    # β diminui quando a amostra aumenta
    print("Erro tipo II - mesmo caso, variando n")
    for n in [5, 15, 30, 60]:
        r = erro_tipo2(mu0=53, mu_real=56, desvio=4, n=n, alfa=0.05)
        print(f"  n = {n:3d}  ->  β = {r['beta']:.4f}")
    print()

    # lâmpadas (aula 10): H1: μ < 127, σ = 10, α = 5%, β = 10% se μ = 120
    r = tamanho_amostra_media(mu0=127, mu_real=120, alfa=0.05, beta=0.10, alternativa="esquerda", desvio_pop=10)
    print("Tamanho de amostra - lâmpadas (média, σ conhecido)")
    print(f"  d = {r['d']:.4f}   n = {r['n_calculado']:.4f} -> {r['n']} lâmpadas\n")

    # proporção: H0: p = 0,5 e queremos detectar p = 0,6
    r = tamanho_amostra_proporcao(p0=0.5, p_real=0.6, alfa=0.05, beta=0.20, alternativa="bilateral")
    print("Tamanho de amostra - proporção (H0: p = 0,5, p real = 0,6, α = 5%, β = 20%)")
    print(f"  n = {r['n_calculado']:.4f} -> {r['n']}\n")

    # variância: H0: σ² = 100 e queremos detectar σ² = 200
    r = tamanho_amostra_variancia(variancia0=100, variancia_real=200, alfa=0.05, beta=0.10, alternativa="direita")
    print("Tamanho de amostra - variância (H0: σ² = 100, σ² real = 200, α = 5%, β = 10%)")
    print(f"  n = {r['n_calculado']:.4f} -> {r['n']}\n")

    # fornecedor (aula 08): proporção de defeituosos com erro máximo 0,03 e 95%
    r = tamanho_amostra_ic_proporcao(erro_max=0.03, nivel_confianca=0.95, p_estimado=0.1)
    print("Tamanho de amostra para IC - proporção (p = 0,1, E0 = 0,03, 95%)")
    print(f"  n = {r['n_calculado']:.4f} -> {r['n']}\n")

    # característica dimensional (aula 08): piloto com 20 peças, S² = 6,66, E0 = 0,5 cm
    r = tamanho_amostra_ic_media(erro_max=0.5, nivel_confianca=0.95,
                                 desvio_amostral=math.sqrt(6.66), n_piloto=20)
    print("Tamanho de amostra para IC - média com amostra piloto (n0 = 20, S² = 6,66, E0 = 0,5)")
    print(f"  {r['distribuicao']}, t = {r['valor_critico']:.4f}")
    print(f"  n = {r['n_calculado']:.4f} -> {r['n']}  (faltam coletar {r['faltam_coletar']})\n")


def exemplos_regressao():
    print("========== PARTE D - CORRELAÇÃO E REGRESSÃO LINEAR ==========\n")

    # exemplo pequeno da aula 11
    x = [2, 4, 5, 5, 6, 8]
    y = [1, 9, 7, 7, 5, 13]
    print(f"Correlação do exemplo pequeno: r = {correlacao(x, y):.4f}\n")

    # notas de algoritmos x estrutura de dados (aula 11): r = 0,66 com n = 12
    print("Teste de correlação - notas (r = 0,66, n = 12)")
    mostra_teste(teste_correlacao(r=0.66, n=12, alfa=0.05, alternativa="bilateral"))

    # rendimento do combustível nos meses após a regulagem (aula 11)
    meses = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    rendimento = [10.7, 10.9, 10.8, 9.3, 9.5, 10.4, 9, 9.3, 7.6, 7.6, 7.9, 7.7]
    modelo = regressao_linear(meses, rendimento, alfa=0.05)
    print("Regressão - rendimento do combustível x meses após a regulagem")
    mostra_regressao(modelo)
    print(f"  previsão para o mês 13: {prever(modelo, 13):.4f}\n")

    # salva o diagrama de dispersão com a reta (o enunciado permite usar plot)
    grafico_regressao(meses, rendimento, modelo, titulo="Rendimento x meses após a regulagem",
                      nome_x="meses após a regulagem", nome_y="rendimento",
                      arquivo="grafico_regressao.png")
    print("  gráfico salvo em grafico_regressao.png\n")


if __name__ == "__main__":
    exemplos_intervalos()
    exemplos_testes()
    exemplos_erros()
    exemplos_regressao()
