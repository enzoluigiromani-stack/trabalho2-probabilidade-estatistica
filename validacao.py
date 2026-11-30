# Validação: compara os resultados das funções com os exemplos resolvidos nas aulas
# (e com alguns casos calculados à parte). Rodar com: python validacao.py

import math
from scipy import stats
from intervalos import (ic_media, ic_proporcao, ic_variancia, resumo_amostra,
                        ic_duas_medias, ic_duas_proporcoes, ic_razao_variancias)
from testes import (teste_media, teste_duas_medias, teste_pareado, teste_proporcao,
                    teste_duas_proporcoes, teste_variancia, teste_duas_variancias)
from erros import (erro_tipo2, tamanho_amostra_media, tamanho_amostra_proporcao,
                   tamanho_amostra_variancia, tamanho_amostra_ic_media, tamanho_amostra_ic_proporcao)
from regressao import correlacao, teste_correlacao, regressao_linear, prever

falhas = 0


def confere(nome, calculado, esperado, tolerancia=0.01):
    global falhas
    if abs(calculado - esperado) <= tolerancia:
        print(f"  OK    {nome}: {calculado:.4f} (esperado {esperado:.4f})")
    else:
        print(f"  ERRO  {nome}: {calculado:.4f} (esperado {esperado:.4f})")
        falhas += 1


def confere_igual(nome, calculado, esperado):
    global falhas
    if calculado == esperado:
        print(f"  OK    {nome}: {calculado}")
    else:
        print(f"  ERRO  {nome}: {calculado} (esperado {esperado})")
        falhas += 1


# verifica se a função recusa uma entrada inválida
def confere_erro(nome, funcao, *args, **kwargs):
    global falhas
    try:
        funcao(*args, **kwargs)
        print(f"  ERRO  {nome}: deveria ter dado ValueError")
        falhas += 1
    except ValueError:
        print(f"  OK    {nome}: entrada recusada")


def valida_intervalos():
    print("=== PARTE A - INTERVALOS DE CONFIANÇA ===")

    # aula 07 - cerveja: σ = 4,5 conhecido, n = 81, x̄ = 346, 95%
    # (o slide calcula E = 1,96 x 0,5 = 0,98)
    r = ic_media(81, 346, 0.95, desvio_pop=4.5)
    confere_igual("cerveja - distribuição", r["distribuicao"], "Z")
    confere("cerveja - margem de erro", r["margem_erro"], 0.98)
    confere("cerveja - limite inferior", r["limite_inferior"], 345.02)
    confere("cerveja - limite superior", r["limite_superior"], 346.98)

    # aula 07 - potência: σ desconhecido, n = 15 -> t com 14 gl
    # obs: o slide mostra S = 1,59, mas o desvio desses 15 dados dá 1,5788 (≈ 1,58).
    # por isso a margem aqui é 0,874 e não 0,8814; os limites arredondados quase não mudam.
    dados = [26.7, 25.8, 24.0, 24.9, 26.4, 25.9, 24.4, 21.7, 24.1, 25.9, 27.3, 26.9, 27.3, 24.8, 23.6]
    resumo = resumo_amostra(dados)
    confere("potência - média", resumo["media"], 25.31)
    confere("potência - desvio", resumo["desvio"], 1.58)
    r = ic_media(resumo["n"], resumo["media"], 0.95, desvio_amostral=resumo["desvio"])
    confere_igual("potência - distribuição", r["distribuicao"], "t")
    confere("potência - t crítico", r["valor_critico"], 2.145)
    confere("potência - limite inferior", r["limite_inferior"], 24.43)
    confere("potência - limite superior", r["limite_superior"], 26.19)

    # σ desconhecido mas n > 30 -> Z usando S (aula 07, atenção 2)
    # dados da API da aula 10: n = 64, x̄ = 142, s = 24
    r = ic_media(64, 142, 0.95, desvio_amostral=24)
    confere_igual("n > 30 sem σ - distribuição", r["distribuicao"], "Z")
    confere("n > 30 sem σ - margem", r["margem_erro"], 1.96 * 24 / 8)

    # n = 30 ainda usa t (a regra é n > 30)
    r = ic_media(30, 10, 0.95, desvio_amostral=2)
    confere_igual("n = 30 sem σ - distribuição", r["distribuicao"], "t")

    # população finita: N = 500 < 20 x 81 -> aplica o fator de correção
    r = ic_media(81, 346, 0.95, desvio_pop=4.5, N=500)
    esperado = 1.96 * 0.5 * math.sqrt((500 - 81) / (500 - 1))
    confere("cerveja com N = 500 - margem", r["margem_erro"], esperado, 0.001)

    # N grande (N >= 20n) não muda nada
    r = ic_media(81, 346, 0.95, desvio_pop=4.5, N=100000)
    confere("cerveja com N = 100000 - margem", r["margem_erro"], 0.98)

    # aula 08 - proporção: 180 de 300, 99% -> [52,70% ; 67,30%]
    r = ic_proporcao(300, 180, 0.99)
    confere("proporção - estimativa", r["estimativa_pontual"], 0.60)
    confere("proporção - limite inferior", r["limite_inferior"], 0.527, 0.001)
    confere("proporção - limite superior", r["limite_superior"], 0.673, 0.001)
    confere_igual("proporção - sem aviso", r["aviso"], None)

    # proporção com população finita: N = 2000 < 20 x 300
    r = ic_proporcao(300, 180, 0.99, N=2000)
    esperado = 2.5758 * math.sqrt(0.6 * 0.4 / 300) * math.sqrt((2000 - 300) / (2000 - 1))
    confere("proporção com N = 2000 - margem", r["margem_erro"], esperado, 0.001)

    # amostra pequena: 2 sucessos em 20 -> np = 2, deve avisar
    r = ic_proporcao(20, 2, 0.95)
    confere_igual("proporção pequena - tem aviso", r["aviso"] is not None, True)

    # aula 08 - variância: n = 16, S² = 169, 95%
    # q' = 6,262 e q = 27,488 (tabela qui-quadrado, gl = 15)
    r = ic_variancia(16, 169, 0.95)
    confere("variância - q'", r["valor_critico"][0], 6.262)
    confere("variância - q", r["valor_critico"][1], 27.488)
    confere("variância - limite inferior", r["limite_inferior"], 15 * 169 / 27.488)
    confere("variância - limite superior", r["limite_superior"], 15 * 169 / 6.262, 0.05)

    # nível de confiança maior -> intervalo mais largo
    r90 = ic_media(81, 346, 0.90, desvio_pop=4.5)
    r99 = ic_media(81, 346, 0.99, desvio_pop=4.5)
    confere_igual("90% mais estreito que 99%", r90["margem_erro"] < r99["margem_erro"], True)

    # entradas inválidas
    confere_erro("nível 95 em vez de 0.95", ic_media, 81, 346, 95, desvio_pop=4.5)
    confere_erro("sem desvio nenhum", ic_media, 81, 346, 0.95)
    confere_erro("desvio negativo", ic_media, 81, 346, 0.95, desvio_pop=-1)
    confere_erro("sucessos > n", ic_proporcao, 10, 11, 0.95)
    confere_erro("N menor que n", ic_proporcao, 300, 180, 0.95, N=200)
    confere_erro("variância zero", ic_variancia, 16, 0, 0.95)
    print()

    print("=== PARTE A - INTERVALOS PARA DUAS AMOSTRAS ===")

    # duas médias com σ conhecidos: (52 - 50) ± 1,96 . √(16/40 + 25/50)
    r = ic_duas_medias(40, 52, 50, 50, 0.95, desvio_pop1=4, desvio_pop2=5)
    confere_igual("μ1 - μ2 σ conhecidos - distribuição", r["distribuicao"], "Z")
    confere("μ1 - μ2 σ conhecidos - margem", r["margem_erro"], 1.959964 * math.sqrt(16 / 40 + 25 / 50), 0.0001)

    # aula 10: IC e teste bilateral são equivalentes.
    # o teste rejeita H0: μ1 = μ2  <->  o zero fica fora do IC de μ1 - μ2 (mesmo α)
    casos_medias = [
        dict(n1=40, media1=52, n2=50, media2=50, desvio_pop1=4, desvio_pop2=5),
        dict(n1=12, media1=20.5, n2=15, media2=18.2, desvio_amostral1=3.1, desvio_amostral2=2.8),
        dict(n1=5, media1=55.6, n2=5, media2=53.0, desvio_amostral1=math.sqrt(17.3), desvio_amostral2=math.sqrt(2.5)),
        dict(n1=10, media1=7.9, n2=14, media2=6.1, desvio_amostral1=1.0, desvio_amostral2=2.5),
    ]
    todas_batem = True
    for alfa in [0.01, 0.05, 0.10]:
        for c in casos_medias:
            ic = ic_duas_medias(nivel_confianca=1 - alfa, **c)
            teste = teste_duas_medias(alfa=alfa, alternativa="bilateral", **c)
            zero_fora = ic["limite_inferior"] > 0 or ic["limite_superior"] < 0
            if zero_fora != teste["rejeita_h0"] or ic["distribuicao"] != teste["distribuicao"]:
                todas_batem = False
    confere_igual("IC de μ1 - μ2 e teste bilateral concordam (12 casos)", todas_batem, True)

    # IC com t combinada conferido com a conta na mão
    r = ic_duas_medias(12, 20.5, 15, 18.2, 0.95, desvio_amostral1=3.1, desvio_amostral2=2.8,
                       variancias_iguais=True)
    s2c = (3.1 ** 2 * 11 + 2.8 ** 2 * 14) / 25
    esperado = stats.t.ppf(0.975, 25) * math.sqrt(s2c * (1 / 12 + 1 / 15))
    confere("μ1 - μ2 t combinada - margem", r["margem_erro"], esperado, 0.0001)

    # aula 09 - revista: 32/80 e 26/50 -> p1 - p2 = -0,12; o IC 95% deve conter o zero (teste não rejeitou)
    r = ic_duas_proporcoes(80, 32, 50, 26, 0.95)
    confere("p1 - p2 revista - estimativa", r["estimativa_pontual"], -0.12, 0.0001)
    esperado = 1.959964 * math.sqrt(0.4 * 0.6 / 80 + 0.52 * 0.48 / 50)
    confere("p1 - p2 revista - margem", r["margem_erro"], esperado, 0.0001)
    confere_igual("p1 - p2 revista - zero dentro do IC", r["limite_inferior"] < 0 < r["limite_superior"], True)

    # aula 09 - concreto: S² = 17,3 e 2,5, n = 5 e 5 -> razão 6,92
    # 90%: F(0,95; 4, 4) = 6,39 -> limite inferior = 6,92 / 6,39 > 1 -> 1 fora, igual ao teste F (rejeitou)
    r90 = ic_razao_variancias(5, 17.3, 5, 2.5, 0.90)
    confere("σ1²/σ2² concreto - estimativa", r90["estimativa_pontual"], 6.92)
    confere("σ1²/σ2² concreto 90% - limite inferior", r90["limite_inferior"], 6.92 / 6.3882, 0.001)
    confere("σ1²/σ2² concreto 90% - limite superior", r90["limite_superior"], 6.92 * 6.3882, 0.01)
    confere_igual("σ1²/σ2² 90% - 1 fora do IC (teste F rejeita)", r90["limite_inferior"] > 1, True)
    r95 = ic_razao_variancias(5, 17.3, 5, 2.5, 0.95)
    confere_igual("σ1²/σ2² 95% - 1 dentro do IC (teste F não rejeita)", r95["limite_inferior"] < 1 < r95["limite_superior"], True)

    # equivalência IC x teste F em vários casos
    todas_batem = True
    for alfa in [0.01, 0.05, 0.10]:
        for (n1, v1, n2, v2) in [(5, 17.3, 5, 2.5), (10, 4.0, 15, 9.5), (20, 3.1, 8, 1.2), (12, 2.0, 12, 2.2)]:
            ic = ic_razao_variancias(n1, v1, n2, v2, 1 - alfa)
            teste = teste_duas_variancias(n1, v1, n2, v2, alfa, "bilateral")
            um_fora = ic["limite_inferior"] > 1 or ic["limite_superior"] < 1
            if um_fora != teste["rejeita_h0"]:
                todas_batem = False
    confere_igual("IC de σ1²/σ2² e teste F concordam (12 casos)", todas_batem, True)

    confere_erro("duas médias sem desvios", ic_duas_medias, 10, 5, 10, 6, 0.95)
    confere_erro("duas proporções com sucessos > n", ic_duas_proporcoes, 10, 11, 10, 5, 0.95)
    confere_erro("razão com variância negativa", ic_razao_variancias, 10, -1, 10, 2, 0.95)
    print()


def valida_testes():
    print("=== PARTE B - TESTES DE HIPÓTESES ===")

    # aula 09 - renderização: μ0 = 0,85, n = 8, x̄ = 0,87, s = 0,010, bilateral, α = 5%
    # slide: t = 5,66 > 2,365 -> rejeita H0
    r = teste_media(8, 0.87, 0.85, 0.05, "bilateral", desvio_amostral=0.010)
    confere_igual("renderização - distribuição", r["distribuicao"], "t")
    confere("renderização - t", r["estatistica"], 5.66)
    confere("renderização - t crítico", r["valor_critico"][1], 2.365)
    confere_igual("renderização - rejeita H0", r["rejeita_h0"], True)

    # aula 10 - API: μ0 = 150, n = 64, x̄ = 142, s = 24, H1: μ < 150 -> Z = -2,67
    r = teste_media(64, 142, 150, 0.05, "esquerda", desvio_amostral=24)
    confere_igual("API - distribuição", r["distribuicao"], "Z")
    confere("API - Z", r["estatistica"], -2.667)
    confere("API - Z crítico", r["valor_critico"], -1.645)
    confere_igual("API - rejeita H0", r["rejeita_h0"], True)

    # mesma estatística, 3 tipos de teste: Z = 1,8 com σ conhecido, α = 5%
    # bilateral: |1,8| < 1,96 não rejeita | direita: 1,8 > 1,645 rejeita | esquerda: não rejeita
    bi = teste_media(36, 10.3, 10, 0.05, "bilateral", desvio_pop=1)
    direita = teste_media(36, 10.3, 10, 0.05, "direita", desvio_pop=1)
    esq = teste_media(36, 10.3, 10, 0.05, "esquerda", desvio_pop=1)
    confere("Z = 1,8 - estatística", bi["estatistica"], 1.8)
    confere_igual("Z = 1,8 bilateral - rejeita", bi["rejeita_h0"], False)
    confere_igual("Z = 1,8 direita - rejeita", direita["rejeita_h0"], True)
    confere_igual("Z = 1,8 esquerda - rejeita", esq["rejeita_h0"], False)
    confere("Z = 1,8 p-valor bilateral = 2 x direita", bi["p_valor"], 2 * direita["p_valor"], 0.0001)

    # duas médias, variâncias conhecidas (conferido na mão)
    r = teste_duas_medias(40, 52, 50, 50, 0.05, "bilateral", desvio_pop1=4, desvio_pop2=5)
    esperado = (52 - 50) / math.sqrt(16 / 40 + 25 / 50)
    confere_igual("duas médias σ conhecidas - distribuição", r["distribuicao"], "Z")
    confere("duas médias σ conhecidas - Z", r["estatistica"], esperado, 0.0001)

    # duas médias, variâncias desconhecidas: confere com a função pronta do scipy
    r = teste_duas_medias(12, 20.5, 15, 18.2, 0.05, "bilateral",
                          desvio_amostral1=3.1, desvio_amostral2=2.8, variancias_iguais=True)
    ref = stats.ttest_ind_from_stats(20.5, 3.1, 12, 18.2, 2.8, 15, equal_var=True)
    confere("t combinada - estatística (scipy)", r["estatistica"], ref.statistic, 0.0001)
    confere("t combinada - p-valor (scipy)", r["p_valor"], ref.pvalue, 0.0001)

    r = teste_duas_medias(12, 20.5, 15, 18.2, 0.05, "bilateral",
                          desvio_amostral1=3.1, desvio_amostral2=2.8, variancias_iguais=False)
    ref = stats.ttest_ind_from_stats(20.5, 3.1, 12, 18.2, 2.8, 15, equal_var=False)
    confere("Welch - estatística (scipy)", r["estatistica"], ref.statistic, 0.0001)
    confere("Welch - p-valor (scipy)", r["p_valor"], ref.pvalue, 0.0001)

    # escolha automática pelo teste F, com os dados do concreto (S² = 17,3 e 2,5; n = 5 e 5)
    # α = 10%: F = 6,92 > 6,39 -> variâncias diferentes -> Welch
    # α = 5%:  F = 6,92 < 9,60 -> não rejeita igualdade -> t combinada
    r10 = teste_duas_medias(5, 55.6, 5, 53.0, 0.10, "bilateral",
                            desvio_amostral1=math.sqrt(17.3), desvio_amostral2=math.sqrt(2.5))
    r05 = teste_duas_medias(5, 55.6, 5, 53.0, 0.05, "bilateral",
                            desvio_amostral1=math.sqrt(17.3), desvio_amostral2=math.sqrt(2.5))
    confere_igual("F automático α = 10% -> diferentes", "diferentes" in r10["motivo"], True)
    confere_igual("F automático α = 5% -> iguais", "iguais" in r05["motivo"], True)

    # aula 10 - pareado: X1 = algoritmo novo, X2 = atual, α = 5%
    # o slide usa d = X2 - X1 (d̄ = 3,4) e H1: μd > 0.
    # aqui d = dados1 - dados2, então passamos (X2, X1) para ficar igual ao slide
    novo = [22, 21, 28, 30, 33, 33, 26, 24, 31, 22]
    atual = [25, 28, 26, 36, 32, 39, 28, 33, 30, 27]
    r = teste_pareado(atual, novo, 0.05, "direita")
    ref = stats.ttest_rel(atual, novo, alternative="greater")
    confere("pareado - T", r["estatistica"], ref.statistic, 0.0001)
    confere("pareado - t crítico (gl = 9)", r["valor_critico"], 1.833)
    confere_igual("pareado - rejeita H0 (novo é mais rápido)", r["rejeita_h0"], True)
    # mesma coisa escrita do outro jeito: H1: μ_novo < μ_atual
    r2 = teste_pareado(novo, atual, 0.05, "esquerda")
    confere("pareado invertido - mesmo p-valor", r2["p_valor"], r["p_valor"], 0.0001)

    # aula 09 - sobrevivência: p0 = 0,60, 530 de 1000, bilateral, α = 5% -> Z = -4,52
    r = teste_proporcao(1000, 530, 0.60, 0.05, "bilateral")
    confere("proporção - Z", r["estatistica"], -4.52)
    confere_igual("proporção - rejeita H0", r["rejeita_h0"], True)

    # aula 09 - revista: 32 de 80 homens e 26 de 50 mulheres, bilateral, α = 5% -> não rejeita
    r = teste_duas_proporcoes(80, 32, 50, 26, 0.05, "bilateral")
    p_c = 58 / 130
    esperado = (0.40 - 0.52) / math.sqrt(p_c * (1 - p_c) * (1 / 80 + 1 / 50))
    confere("duas proporções - Z", r["estatistica"], esperado, 0.0001)
    confere_igual("duas proporções - rejeita H0", r["rejeita_h0"], False)

    # aula 09 - autenticação: σ0 = 10 ms (σ0² = 100), n = 16, S² = 169, α = 5%
    # slide: 25,35 > 25 -> rejeita (cauda da direita, "desregulado" = mais instável)
    r = teste_variancia(16, 169, 100, 0.05, "direita")
    confere("variância - χ²", r["estatistica"], 25.35)
    confere("variância - q crítico", r["valor_critico"], 25.0, 0.01)
    confere_igual("variância - rejeita H0", r["rejeita_h0"], True)
    r = teste_variancia(16, 169, 100, 0.05, "bilateral")
    confere_igual("variância bilateral (q = 27,49) - rejeita H0", r["rejeita_h0"], False)

    # aula 09 - concreto: S²x = 17,3 e S²y = 2,5, n = 5 e 5, α = 10%, bilateral
    # slide: F = 6,92 > 6,39 -> rejeita
    r = teste_duas_variancias(5, 17.3, 5, 2.5, 0.10, "bilateral")
    confere("F - estatística", r["estatistica"], 6.92)
    confere("F - crítico", r["valor_critico"], 6.39)
    confere_igual("F - rejeita H0", r["rejeita_h0"], True)
    # ordem trocada: maior sobre menor dá o mesmo F
    r = teste_duas_variancias(5, 2.5, 5, 17.3, 0.10, "bilateral")
    confere("F com ordem trocada", r["estatistica"], 6.92)

    # em todos os testes, a decisão pelo valor crítico tem que bater com a do p-valor
    casos = [
        teste_media(8, 0.87, 0.85, 0.05, "bilateral", desvio_amostral=0.010),
        teste_media(20, 9.5, 10, 0.01, "esquerda", desvio_amostral=1.2),
        teste_duas_medias(12, 20.5, 15, 18.2, 0.05, "direita", desvio_amostral1=3.1, desvio_amostral2=2.8),
        teste_proporcao(200, 90, 0.5, 0.10, "esquerda"),
        teste_duas_proporcoes(80, 32, 50, 26, 0.05, "esquerda"),
        teste_variancia(16, 169, 100, 0.05, "bilateral"),
        teste_variancia(25, 60, 100, 0.05, "esquerda"),
        teste_duas_variancias(5, 17.3, 5, 2.5, 0.05, "direita"),
        teste_duas_variancias(5, 17.3, 5, 2.5, 0.05, "esquerda"),
    ]
    todas_batem = True
    for c in casos:
        if c["rejeita_h0"] != (c["p_valor"] < c["alfa"]):
            todas_batem = False
    confere_igual("valor crítico e p-valor levam à mesma decisão", todas_batem, True)

    # entradas inválidas
    confere_erro("alternativa escrita errado", teste_media, 8, 0.87, 0.85, 0.05, "maior", desvio_amostral=0.01)
    confere_erro("p0 = 1.5", teste_proporcao, 100, 50, 1.5)
    confere_erro("alfa = 5 em vez de 0.05", teste_variancia, 16, 169, 100, 5)
    confere_erro("pareado com tamanhos diferentes", teste_pareado, [1, 2, 3], [1, 2])
    confere_erro("duas médias sem desvios", teste_duas_medias, 10, 5, 10, 6)
    print()


def valida_erros():
    print("=== PARTE C - ERRO TIPO II E TAMANHO DE AMOSTRA ===")

    # aula 10 - exemplo do β: H0: μ = 53, σ = 4, n = 15, α = 5%, bilateral, μ real = 56
    # slide: região de aceitação [50,975 ; 55,024] e β ≈ 0,17
    r = erro_tipo2(53, 56, 4, 15, 0.05, "bilateral")
    confere("β - limite inferior da aceitação", r["regiao_aceitacao"][0], 50.975)
    confere("β - limite superior da aceitação", r["regiao_aceitacao"][1], 55.024)
    confere("β - z inferior", r["z_padronizado"][0], -4.865)
    confere("β - z superior", r["z_padronizado"][1], -0.945)
    confere("β", r["beta"], 0.17)

    # mesma coisa pela fórmula do slide: β = Fz(zα/2 - d√n) - Fz(-zα/2 - d√n), d = |μ - μ0|/σ
    d = 3 / 4
    z = stats.norm.ppf(0.975)
    beta_formula = stats.norm.cdf(z - d * math.sqrt(15)) - stats.norm.cdf(-z - d * math.sqrt(15))
    confere("β pela fórmula do slide", r["beta"], beta_formula, 0.0001)

    # se a média real for igual a μ0, β = 1 - α
    r = erro_tipo2(53, 53, 4, 15, 0.05, "bilateral")
    confere("β com μ real = μ0 (deve dar 1 - α)", r["beta"], 0.95, 0.0001)

    # aula 10 - lâmpadas: H0: μ = 127, H1: μ < 127, σ = 10, α = 5%, β = 10% se μ = 120
    # slide: n = 17,48 -> 18 lâmpadas
    r = tamanho_amostra_media(127, 120, 0.05, 0.10, "esquerda", desvio_pop=10)
    confere("lâmpadas - d", r["d"], 0.7)
    confere("lâmpadas - n calculado", r["n_calculado"], 17.48)
    confere_igual("lâmpadas - n", r["n"], 18)
    # conferindo com o β: com 18 lâmpadas β <= 10%, com 17 ainda passa de 10%
    b18 = erro_tipo2(127, 120, 10, 18, 0.05, "esquerda")["beta"]
    b17 = erro_tipo2(127, 120, 10, 17, 0.05, "esquerda")["beta"]
    confere_igual(f"lâmpadas - β com n = 18 ({b18:.4f}) <= 0,10", b18 <= 0.10, True)
    confere_igual(f"lâmpadas - β com n = 17 ({b17:.4f}) > 0,10", b17 > 0.10, True)

    # bilateral pede amostra maior que unilateral (z(α/2) > z(α))
    bi = tamanho_amostra_media(127, 120, 0.05, 0.10, "bilateral", desvio_pop=10)
    confere_igual("bilateral precisa de n maior", bi["n"] > 18, True)

    # média sem σ, usando amostra piloto (t)
    r = tamanho_amostra_media(127, 120, 0.05, 0.10, "esquerda", desvio_amostral=10, n_piloto=10)
    t_a = stats.t.ppf(0.95, 9)
    t_b = stats.t.ppf(0.90, 9)
    confere("média com t - n calculado", r["n_calculado"], ((t_a + t_b) * 10 / 7) ** 2, 0.0001)
    confere_igual("média com t - n maior que com Z", r["n"] > 18, True)

    # proporção: H0: p = 0,5, p real = 0,6, α = 5% bilateral, β = 20%
    r = tamanho_amostra_proporcao(0.5, 0.6, 0.05, 0.20, "bilateral")
    esperado = ((1.959964 * 0.5 + 0.841621 * math.sqrt(0.24)) / 0.1) ** 2
    confere("proporção - n calculado", r["n_calculado"], esperado, 0.01)
    # poder com o n encontrado (aproximação normal) deve ser pelo menos 80%
    n = r["n"]
    p_sup = 0.5 + 1.959964 * math.sqrt(0.25 / n)
    p_inf = 0.5 - 1.959964 * math.sqrt(0.25 / n)
    ep_real = math.sqrt(0.24 / n)
    beta_real = stats.norm.cdf((p_sup - 0.6) / ep_real) - stats.norm.cdf((p_inf - 0.6) / ep_real)
    confere_igual(f"proporção - β com n = {n} ({beta_real:.4f}) <= 0,20", beta_real <= 0.20, True)

    # variância: H0: σ² = 100, σ² real = 200, α = 5%, β = 10%, H1: σ² > 100
    # conferindo com o poder EXATO do teste qui-quadrado
    r = tamanho_amostra_variancia(100, 200, 0.05, 0.10, "direita")
    n = r["n"]

    def beta_exato(n):
        q = stats.chi2.ppf(0.95, n - 1)
        return stats.chi2.cdf(q * 100 / 200, n - 1)

    confere_igual("variância - n", n, 37)
    confere_igual(f"variância - β exato com n = {n} ({beta_exato(n):.4f}) <= 0,10", beta_exato(n) <= 0.10, True)
    confere_igual(f"variância - β exato com n = {n - 1} ({beta_exato(n - 1):.4f}) > 0,10", beta_exato(n - 1) > 0.10, True)
    # usando F = σ²/σ0² direto (como está escrito no slide) daria n = 10, e o β real seria enorme
    confere_igual(f"variância - com n = 10 o β exato seria {beta_exato(10):.2f}", beta_exato(10) > 0.5, True)

    # aula 08 - proporção pelo erro máximo: p = 0,1, E0 = 0,03, 95% -> n = 384,16 = 385
    # (o slide usa z = 1,96 arredondado; o scipy usa 1,959964, por isso dá 384,15)
    r = tamanho_amostra_ic_proporcao(0.03, 0.95, 0.1)
    confere("IC proporção - n calculado", r["n_calculado"], 384.16, 0.05)
    confere_igual("IC proporção - n", r["n"], 385)
    # sem estimativa de p usa 0,5 -> maior n
    r = tamanho_amostra_ic_proporcao(0.03, 0.95)
    confere_igual("IC proporção sem p -> usa 0,5", r["p_usado"], 0.5)
    confere_igual("IC proporção sem p -> n = 1068", r["n"], 1068)

    # aula 08 - média com amostra piloto: n0 = 20 (t = 2,093, gl = 19), S² = 6,66, E0 = 0,5 -> 117
    r = tamanho_amostra_ic_media(0.5, 0.95, desvio_amostral=math.sqrt(6.66), n_piloto=20)
    confere("IC média piloto - t", r["valor_critico"], 2.093)
    confere("IC média piloto - n calculado", r["n_calculado"], 116.7, 0.05)
    confere_igual("IC média piloto - n", r["n"], 117)
    confere_igual("IC média piloto - faltam coletar", r["faltam_coletar"], 97)

    # média com σ conhecido: σ = 10, E0 = 2, 95% -> (1,96 x 10 / 2)² = 96,04 -> 97
    r = tamanho_amostra_ic_media(2, 0.95, desvio_pop=10)
    confere_igual("IC média σ conhecido - n", r["n"], 97)
    # conferindo: com n = 97 a margem do IC fica <= 2
    margem = ic_media(97, 0, 0.95, desvio_pop=10)["margem_erro"]
    confere_igual(f"IC com n = 97 tem margem {margem:.4f} <= 2", margem <= 2, True)

    # entradas inválidas
    confere_erro("H1 à esquerda com μ real maior", tamanho_amostra_media, 127, 130, 0.05, 0.1, "esquerda", desvio_pop=10)
    confere_erro("μ real igual a μ0", tamanho_amostra_media, 127, 127, 0.05, 0.1, desvio_pop=10)
    confere_erro("β = 1.2", tamanho_amostra_media, 127, 120, 0.05, 1.2, desvio_pop=10)
    confere_erro("média sem desvio", tamanho_amostra_media, 127, 120, 0.05, 0.1)
    confere_erro("β com desvio zero", erro_tipo2, 53, 56, 0, 15)
    confere_erro("erro máximo negativo", tamanho_amostra_ic_proporcao, -0.03, 0.95)
    print()


def valida_regressao():
    print("=== PARTE D - CORRELAÇÃO E REGRESSÃO LINEAR ===")

    # aula 11 - exemplo pequeno: x = [2, 4, 5, 5, 6, 8], y = [1, 9, 7, 7, 5, 13]
    # slide: Σx = 30, Σy = 42, Σx² = 170, Σy² = 374, Σxy = 242 e soma de x'y' = 4 -> r = 4/5 = 0,8
    x = [2, 4, 5, 5, 6, 8]
    y = [1, 9, 7, 7, 5, 13]
    confere("exemplo pequeno - r", correlacao(x, y), 0.8, 0.0001)
    confere("r de (x, y) = r de (y, x)", correlacao(y, x), 0.8, 0.0001)

    # aula 11 - compressão de dados (18 ensaios): r(X1,X2) = 0,75; r(X2,X3) = -0,84; r(X1,X3) = -0,88
    x1 = [8.70, 11.68, 8.30, 12.00, 9.50, 8.58, 10.68, 6.32, 8.20, 13.24, 9.10, 8.33,
          11.34, 7.48, 12.68, 8.76, 9.93, 6.50]
    x2 = [38.42, 46.93, 38.05, 47.04, 50.90, 34.10, 48.23, 27.74, 39.20, 60.24, 40.58, 41.07,
          41.94, 35.53, 38.42, 45.26, 40.70, 29.66]
    x3 = [5.54, 2.83, 5.58, 1.10, 0.64, 7.25, 1.88, 9.92, 5.63, 0.58, 3.64, 5.87,
          3.32, 6.00, 0.36, 4.14, 5.48, 8.98]
    confere("compressão - r(X1, X2)", correlacao(x1, x2), 0.75, 0.005)
    confere("compressão - r(X2, X3)", correlacao(x2, x3), -0.84, 0.005)
    confere("compressão - r(X1, X3)", correlacao(x1, x3), -0.88, 0.005)

    # aula 11 - notas: r = 0,66, n = 12, α = 5%, bilateral -> t = 2,778 > 2,228, rejeita
    r = teste_correlacao(0.66, 12, 0.05, "bilateral")
    confere("correlação - t", r["estatistica"], 2.778)
    confere("correlação - t crítico (gl = 10)", r["valor_critico"][1], 2.228)
    confere_igual("correlação - rejeita H0", r["rejeita_h0"], True)

    # aula 11 - rendimento do combustível x meses após a regulagem
    # slide: Σx = 78, Σy = 110,7, Σx² = 650, Σy² = 1039,55, Σxy = 673,1 e R² = 83,81%
    meses = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    rendimento = [10.7, 10.9, 10.8, 9.3, 9.5, 10.4, 9, 9.3, 7.6, 7.6, 7.9, 7.7]
    m = regressao_linear(meses, rendimento, 0.05)
    confere("combustível - b0 (slide: 11,34)", m["b0"], 11.34, 0.005)
    confere("combustível - b1 (slide: -0,325)", m["b1"], -0.325, 0.001)
    confere("combustível - SQTot", m["sq_total"], 18.3425, 0.0001)
    # o slide arredonda b0 = 11,34 e b1 = -0,325 antes de calcular o SQE e chega em
    # SQE = 2,9695 e R² = 0,8381. a fórmula do SQE subtrai números grandes, então
    # o arredondamento pesa muito. com os coeficientes exatos: SQE = 3,2545 e R² = 0,8226
    sqe_slide = 1039.55 - 11.34 * 110.7 - (-0.325) * 673.1
    confere("combustível - SQE com b arredondados (slide)", sqe_slide, 2.9695, 0.0001)
    confere("combustível - R² com b arredondados (slide)", (18.3425 - sqe_slide) / 18.3425, 0.8381, 0.0001)
    confere("combustível - R² com b exatos", m["r2"], 0.8226, 0.0001)

    # conferindo com a função pronta do scipy
    ref = stats.linregress(meses, rendimento)
    confere("combustível - b1 (scipy)", m["b1"], ref.slope, 0.0001)
    confere("combustível - b0 (scipy)", m["b0"], ref.intercept, 0.0001)
    confere("combustível - r (scipy)", m["r"], ref.rvalue, 0.0001)
    confere("combustível - erro padrão de b1 (scipy)", m["erro_padrao_b1"], ref.stderr, 0.0001)
    confere("combustível - p-valor de β1 (scipy)", m["p_valor"], ref.pvalue, 0.0001)
    confere("combustível - R² = r²", m["r2"], correlacao(meses, rendimento) ** 2, 0.0001)
    confere_igual("combustível - rejeita H0: β1 = 0", m["rejeita_h0"], True)

    # IC para β1 e teste devem concordar: rejeita H0 <-> o zero fica fora do IC
    ic = m["ic_b1"]
    confere_igual("combustível - zero fora do IC de β1", ic[0] > 0 or ic[1] < 0, True)

    # previsão: ŷ = b0 + b1.x
    confere("previsão para x = 13", prever(m, 13), m["b0"] + m["b1"] * 13, 0.0001)

    # pontos em cima de uma reta: y = 3 + 2x -> b0 = 3, b1 = 2, R² = 1
    m = regressao_linear([1, 2, 3, 4], [5, 7, 9, 11])
    confere("reta perfeita - b0", m["b0"], 3, 0.0001)
    confere("reta perfeita - b1", m["b1"], 2, 0.0001)
    confere("reta perfeita - R²", m["r2"], 1, 0.0001)

    # dados sem relação: não deve rejeitar H0: β1 = 0
    m = regressao_linear([1, 2, 3, 4, 5, 6, 7, 8], [5, 3, 6, 2, 5, 4, 3, 5])
    confere_igual("sem relação - não rejeita H0", m["rejeita_h0"], False)
    ic = m["ic_b1"]
    confere_igual("sem relação - zero dentro do IC de β1", ic[0] < 0 < ic[1], True)

    # entradas inválidas
    confere_erro("x e y de tamanhos diferentes", correlacao, [1, 2, 3], [1, 2])
    confere_erro("só 2 pontos", regressao_linear, [1, 2], [3, 4])
    confere_erro("x constante", regressao_linear, [2, 2, 2], [1, 2, 3])
    confere_erro("r = 1 no teste", teste_correlacao, 1, 10)
    print()


if __name__ == "__main__":
    valida_intervalos()
    valida_testes()
    valida_erros()
    valida_regressao()

    if falhas == 0:
        print("Tudo certo: todos os resultados conferem.")
    else:
        print(f"{falhas} verificação(ões) falharam.")
