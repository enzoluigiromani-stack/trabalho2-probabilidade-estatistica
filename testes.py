# Parte B - Testes de hipóteses (média, proporção e variância)

import math
from scipy import stats
from intervalos import verifica_nivel, resumo_amostra


# alternativa pode ser "bilateral", "esquerda" ou "direita"
# bilateral -> H1 com ≠ | esquerda -> H1 com < | direita -> H1 com >
SIMBOLOS_H1 = {"bilateral": "≠", "esquerda": "<", "direita": ">"}


def verifica_alternativa(alternativa):
    if alternativa not in SIMBOLOS_H1:
        raise ValueError('alternativa deve ser "bilateral", "esquerda" ou "direita"')


# decisão para distribuições simétricas (Z e t)
# dist: a distribuição do scipy já montada, ex: stats.norm() ou stats.t(gl)
def decide_simetrica(estatistica, dist, alfa, alternativa):
    if alternativa == "bilateral":
        critico = float(dist.ppf(1 - alfa / 2))
        rejeita = abs(estatistica) > critico
        p_valor = 2 * float(dist.sf(abs(estatistica)))
        regra = f"|{estatistica:.4f}| > {critico:.4f}"
        critico = (-critico, critico)
    elif alternativa == "direita":
        critico = float(dist.ppf(1 - alfa))
        rejeita = estatistica > critico
        p_valor = float(dist.sf(estatistica))
        regra = f"{estatistica:.4f} > {critico:.4f}"
    else:
        critico = float(dist.ppf(alfa))
        rejeita = estatistica < critico
        p_valor = float(dist.cdf(estatistica))
        regra = f"{estatistica:.4f} < {critico:.4f}"

    return critico, p_valor, rejeita, regra


# monta o dicionário de resposta, igual para todos os testes
def monta_resultado(h0, h1, distribuicao, motivo, estatistica, critico, p_valor, rejeita, regra, alfa):
    if rejeita:
        conclusao = (f"Rejeita H0 ao nível de {alfa * 100:g}% de significância "
                     f"({regra}). Há evidência a favor de H1.")
    else:
        conclusao = (f"Não rejeita H0 ao nível de {alfa * 100:g}% de significância "
                     f"(não vale {regra}). Os dados não trazem evidência suficiente contra H0.")

    return {
        "h0": h0,
        "h1": h1,
        "distribuicao": distribuicao,
        "motivo": motivo,
        "estatistica": estatistica,
        "valor_critico": critico,
        "p_valor": p_valor,
        "alfa": alfa,
        "rejeita_h0": rejeita,
        "conclusao": conclusao,
    }


# ---------------------------------------------------------------
# MÉDIA
# ---------------------------------------------------------------

# teste de uma média contra um valor padrão mu0
def teste_media(n, media, mu0, alfa=0.05, alternativa="bilateral", desvio_pop=None, desvio_amostral=None):
    verifica_nivel(alfa)
    verifica_alternativa(alternativa)
    if n < 2:
        raise ValueError("n deve ser pelo menos 2")
    if desvio_pop is None and desvio_amostral is None:
        raise ValueError("informe desvio_pop ou desvio_amostral")

    # mesma regra do IC: Z se σ conhecido ou n > 30, senão t
    if desvio_pop is not None:
        desvio = desvio_pop
        dist = stats.norm()
        distribuicao = "Z"
        motivo = "variância populacional conhecida"
    elif n > 30:
        desvio = desvio_amostral
        dist = stats.norm()
        distribuicao = "Z"
        motivo = "variância desconhecida, mas n > 30: usa S no lugar de σ"
    else:
        desvio = desvio_amostral
        dist = stats.t(n - 1)
        distribuicao = "t"
        motivo = f"variância desconhecida e n <= 30, gl = {n - 1}"

    if desvio <= 0:
        raise ValueError("o desvio padrão deve ser positivo")

    estatistica = (media - mu0) / (desvio / math.sqrt(n))
    critico, p_valor, rejeita, regra = decide_simetrica(estatistica, dist, alfa, alternativa)

    h0 = f"μ = {mu0}"
    h1 = f"μ {SIMBOLOS_H1[alternativa]} {mu0}"
    return monta_resultado(h0, h1, distribuicao, motivo, estatistica, critico, p_valor, rejeita, regra, alfa)


# comparação entre duas médias (amostras independentes)
# se as variâncias populacionais forem conhecidas -> Z
# se forem desconhecidas -> t, com variâncias iguais (S² combinado) ou diferentes (Welch)
# variancias_iguais: True, False ou None (None = decide pelo teste F)
def teste_duas_medias(n1, media1, n2, media2, alfa=0.05, alternativa="bilateral",
                      desvio_pop1=None, desvio_pop2=None,
                      desvio_amostral1=None, desvio_amostral2=None,
                      variancias_iguais=None):
    verifica_nivel(alfa)
    verifica_alternativa(alternativa)
    if n1 < 2 or n2 < 2:
        raise ValueError("cada amostra precisa ter pelo menos 2 elementos")

    if desvio_pop1 is not None and desvio_pop2 is not None:
        # variâncias conhecidas
        if desvio_pop1 <= 0 or desvio_pop2 <= 0:
            raise ValueError("os desvios padrão devem ser positivos")
        erro_padrao = math.sqrt(desvio_pop1 ** 2 / n1 + desvio_pop2 ** 2 / n2)
        dist = stats.norm()
        distribuicao = "Z"
        motivo = "variâncias populacionais conhecidas"

    elif desvio_amostral1 is not None and desvio_amostral2 is not None:
        if desvio_amostral1 <= 0 or desvio_amostral2 <= 0:
            raise ValueError("os desvios padrão devem ser positivos")
        s1 = desvio_amostral1 ** 2
        s2 = desvio_amostral2 ** 2

        # se o usuário não disse, verifica a igualdade das variâncias com o teste F
        texto_f = ""
        if variancias_iguais is None:
            teste_f = teste_duas_variancias(n1, s1, n2, s2, alfa, "bilateral")
            variancias_iguais = not teste_f["rejeita_h0"]
            texto_f = f" (decidido pelo teste F, F = {teste_f['estatistica']:.4f})"

        if variancias_iguais:
            # variância combinada (S² ponderado)
            gl = n1 + n2 - 2
            s2_combinada = (s1 * (n1 - 1) + s2 * (n2 - 1)) / gl
            erro_padrao = math.sqrt((1 / n1 + 1 / n2) * s2_combinada)
            motivo = f"variâncias desconhecidas e iguais{texto_f}, gl = {gl}"
        else:
            # Welch: graus de liberdade aproximados
            a = s1 / n1
            b = s2 / n2
            gl = (a + b) ** 2 / (a ** 2 / (n1 - 1) + b ** 2 / (n2 - 1))
            erro_padrao = math.sqrt(a + b)
            motivo = f"variâncias desconhecidas e diferentes{texto_f}, gl = {gl:.2f}"

        dist = stats.t(gl)
        distribuicao = "t"
    else:
        raise ValueError("informe os dois desvios populacionais ou os dois desvios amostrais")

    estatistica = (media1 - media2) / erro_padrao
    critico, p_valor, rejeita, regra = decide_simetrica(estatistica, dist, alfa, alternativa)

    h0 = "μ1 = μ2"
    h1 = f"μ1 {SIMBOLOS_H1[alternativa]} μ2"
    return monta_resultado(h0, h1, distribuicao, motivo, estatistica, critico, p_valor, rejeita, regra, alfa)


# teste para amostras pareadas: trabalha com a diferença d = dados1 - dados2
def teste_pareado(dados1, dados2, alfa=0.05, alternativa="bilateral"):
    verifica_nivel(alfa)
    verifica_alternativa(alternativa)
    if len(dados1) != len(dados2):
        raise ValueError("as duas amostras pareadas devem ter o mesmo tamanho")

    diferencas = []
    for i in range(len(dados1)):
        diferencas.append(dados1[i] - dados2[i])

    resumo = resumo_amostra(diferencas)
    n = resumo["n"]
    if resumo["desvio"] == 0:
        raise ValueError("todas as diferenças são iguais, o desvio das diferenças é zero")

    estatistica = resumo["media"] / (resumo["desvio"] / math.sqrt(n))
    dist = stats.t(n - 1)
    critico, p_valor, rejeita, regra = decide_simetrica(estatistica, dist, alfa, alternativa)

    h0 = "μd = 0  (d = dados1 - dados2)"
    h1 = f"μd {SIMBOLOS_H1[alternativa]} 0"
    motivo = f"amostras pareadas, d̄ = {resumo['media']:.4f}, Sd = {resumo['desvio']:.4f}, gl = {n - 1}"
    return monta_resultado(h0, h1, "t", motivo, estatistica, critico, p_valor, rejeita, regra, alfa)


# ---------------------------------------------------------------
# PROPORÇÃO
# ---------------------------------------------------------------

# teste de uma proporção contra um valor padrão p0
def teste_proporcao(n, sucessos, p0, alfa=0.05, alternativa="bilateral"):
    verifica_nivel(alfa)
    verifica_alternativa(alternativa)
    if n <= 0:
        raise ValueError("n deve ser positivo")
    if sucessos < 0 or sucessos > n:
        raise ValueError("sucessos deve estar entre 0 e n")
    if p0 <= 0 or p0 >= 1:
        raise ValueError("p0 deve estar entre 0 e 1")

    p_chapeu = sucessos / n
    # no teste o erro padrão usa p0 (o valor de H0), não p chapéu
    estatistica = (p_chapeu - p0) / math.sqrt(p0 * (1 - p0) / n)
    critico, p_valor, rejeita, regra = decide_simetrica(estatistica, stats.norm(), alfa, alternativa)

    motivo = f"aproximação da binomial pela normal, p̂ = {p_chapeu:.4f}"
    if n * p0 <= 5 or n * (1 - p0) <= 5:
        motivo += " (atenção: np0 ou n(1-p0) <= 5, aproximação fraca)"

    h0 = f"p = {p0}"
    h1 = f"p {SIMBOLOS_H1[alternativa]} {p0}"
    return monta_resultado(h0, h1, "Z", motivo, estatistica, critico, p_valor, rejeita, regra, alfa)


# comparação entre duas proporções, usando a proporção combinada
def teste_duas_proporcoes(n1, sucessos1, n2, sucessos2, alfa=0.05, alternativa="bilateral"):
    verifica_nivel(alfa)
    verifica_alternativa(alternativa)
    if n1 <= 0 or n2 <= 0:
        raise ValueError("n1 e n2 devem ser positivos")
    if sucessos1 < 0 or sucessos1 > n1 or sucessos2 < 0 or sucessos2 > n2:
        raise ValueError("os sucessos devem estar entre 0 e n de cada amostra")

    p1 = sucessos1 / n1
    p2 = sucessos2 / n2
    p_combinada = (sucessos1 + sucessos2) / (n1 + n2)

    if p_combinada == 0 or p_combinada == 1:
        raise ValueError("proporção combinada igual a 0 ou 1, não dá para fazer o teste")

    erro_padrao = math.sqrt(p_combinada * (1 - p_combinada) / n1 + p_combinada * (1 - p_combinada) / n2)
    estatistica = (p1 - p2) / erro_padrao
    critico, p_valor, rejeita, regra = decide_simetrica(estatistica, stats.norm(), alfa, alternativa)

    motivo = f"p̂1 = {p1:.4f}, p̂2 = {p2:.4f}, proporção combinada = {p_combinada:.4f}"
    h0 = "p1 = p2"
    h1 = f"p1 {SIMBOLOS_H1[alternativa]} p2"
    return monta_resultado(h0, h1, "Z", motivo, estatistica, critico, p_valor, rejeita, regra, alfa)


# ---------------------------------------------------------------
# VARIÂNCIA
# ---------------------------------------------------------------

# teste de uma variância contra um valor padrão (população normal)
def teste_variancia(n, variancia_amostral, variancia0, alfa=0.05, alternativa="bilateral"):
    verifica_nivel(alfa)
    verifica_alternativa(alternativa)
    if n < 2:
        raise ValueError("n deve ser pelo menos 2")
    if variancia_amostral <= 0 or variancia0 <= 0:
        raise ValueError("as variâncias devem ser positivas")

    gl = n - 1
    estatistica = gl * variancia_amostral / variancia0
    dist = stats.chi2(gl)

    # a qui-quadrado não é simétrica: cada cauda tem seu ponto (q' à esquerda, q à direita)
    if alternativa == "bilateral":
        q_linha = float(dist.ppf(alfa / 2))
        q = float(dist.ppf(1 - alfa / 2))
        critico = (q_linha, q)
        rejeita = estatistica < q_linha or estatistica > q
        p_valor = min(1, 2 * min(float(dist.cdf(estatistica)), float(dist.sf(estatistica))))
        regra = f"{estatistica:.4f} fora de [{q_linha:.4f} ; {q:.4f}]"
    elif alternativa == "direita":
        critico = float(dist.ppf(1 - alfa))
        rejeita = estatistica > critico
        p_valor = float(dist.sf(estatistica))
        regra = f"{estatistica:.4f} > {critico:.4f}"
    else:
        critico = float(dist.ppf(alfa))
        rejeita = estatistica < critico
        p_valor = float(dist.cdf(estatistica))
        regra = f"{estatistica:.4f} < {critico:.4f}"

    h0 = f"σ² = {variancia0}"
    h1 = f"σ² {SIMBOLOS_H1[alternativa]} {variancia0}"
    motivo = f"gl = {gl}"
    return monta_resultado(h0, h1, "Qui-quadrado", motivo, estatistica, critico, p_valor, rejeita, regra, alfa)


# teste de homogeneidade de variâncias (teste F)
# bilateral: variância maior / variância menor, compara com F(α/2)
# unilateral: a variância que H1 diz ser maior vai no numerador, compara com F(α)
def teste_duas_variancias(n1, variancia1, n2, variancia2, alfa=0.05, alternativa="bilateral"):
    verifica_nivel(alfa)
    verifica_alternativa(alternativa)
    if n1 < 2 or n2 < 2:
        raise ValueError("cada amostra precisa ter pelo menos 2 elementos")
    if variancia1 <= 0 or variancia2 <= 0:
        raise ValueError("as variâncias devem ser positivas")

    if alternativa == "bilateral":
        if variancia1 >= variancia2:
            estatistica = variancia1 / variancia2
            gl_num, gl_den = n1 - 1, n2 - 1
        else:
            estatistica = variancia2 / variancia1
            gl_num, gl_den = n2 - 1, n1 - 1
        area = alfa / 2
    elif alternativa == "direita":
        # H1: σ1² > σ2²
        estatistica = variancia1 / variancia2
        gl_num, gl_den = n1 - 1, n2 - 1
        area = alfa
    else:
        # H1: σ1² < σ2²  ->  mesma coisa que σ2² > σ1²
        estatistica = variancia2 / variancia1
        gl_num, gl_den = n2 - 1, n1 - 1
        area = alfa

    dist = stats.f(gl_num, gl_den)
    critico = float(dist.ppf(1 - area))
    rejeita = estatistica > critico

    p_valor = float(dist.sf(estatistica))
    if alternativa == "bilateral":
        p_valor = min(1, 2 * p_valor)

    regra = f"{estatistica:.4f} > {critico:.4f}"
    h0 = "σ1² = σ2²"
    h1 = f"σ1² {SIMBOLOS_H1[alternativa]} σ2²"
    motivo = f"gl numerador = {gl_num}, gl denominador = {gl_den}"
    return monta_resultado(h0, h1, "F", motivo, estatistica, critico, p_valor, rejeita, regra, alfa)


# mostra o resultado de um teste de forma organizada
def mostra_teste(resultado):
    print(f"  H0: {resultado['h0']}")
    print(f"  H1: {resultado['h1']}")
    print(f"  distribuição:      {resultado['distribuicao']} -> {resultado['motivo']}")
    print(f"  estatística:       {resultado['estatistica']:.4f}")

    critico = resultado["valor_critico"]
    if isinstance(critico, tuple):
        print(f"  valores críticos:  {critico[0]:.4f} e {critico[1]:.4f}")
    else:
        print(f"  valor crítico:     {critico:.4f}")

    print(f"  p-valor:           {resultado['p_valor']:.6f}")
    print(f"  conclusão:         {resultado['conclusao']}")
    print()
